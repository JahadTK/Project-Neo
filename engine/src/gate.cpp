// Project Neo: who has the card when several conversations share it (gate.h).
#include "gate.h"
#include "util.h"

#include <algorithm>
#include <chrono>

namespace neo {

namespace {
// after a step its request handles the tokens (decoding, sending) and asks for the next one, usually within 1 ms. A thread that has the
// card waits this long for it; a request that stays away longer has ended, or its client is slow
constexpr double SOON = 0.004;
std::chrono::duration<double> sec(double s) { return std::chrono::duration<double>(std::max(0.0, s)); }
}  // namespace

CardGate::CardGate(Model& m, int slots) : m_(m), prompt_(slots), last_(slots, 0.0) {
    m_.set_on_layer([this] { layer(); });
}
CardGate::~CardGate() { m_.set_on_layer(nullptr); }

CardGate::Stats CardGate::stats() {
    std::lock_guard<std::mutex> l(mu_);
    return st_;
}

bool CardGate::coming() const {
    const double t = now_s();
    for (size_t i = 0; i < last_.size(); ++i) {
        if (t - last_[i] > SOON) continue;
        bool here = false;
        for (const Req* r : steps_) here |= r->slot == (int)i;
        if (!here) return true;
    }
    return false;
}

// what reading since mark_ has earned the writers, if there are any
void CardGate::earn(double now) {
    if (writers()) credit_ = std::min(credit_ + (now - mark_) * share_, 0.25 * std::max(1.0, share_));
    else credit_ = 0;
    mark_ = now;
}

void CardGate::set_share(double s) {
    std::lock_guard<std::mutex> l(mu_);
    share_ = std::max(0.0, s);
}
void CardGate::set_order(int o) {
    std::lock_guard<std::mutex> l(mu_);
    order_ = o;
    cv_.notify_all();
}

void CardGate::begin_prompt(int slot) {
    std::lock_guard<std::mutex> l(mu_);
    prompt_[slot] = {++tickets_, 0, 0};  // what it must read is known once it has looked for what is there (Generator::prefill)
}
void CardGate::end_prompt(int slot) {
    std::lock_guard<std::mutex> l(mu_);
    prompt_[slot] = {};
}

const CardGate::Reader* CardGate::next_reader() const {
    const Reader* best = nullptr;
    auto before = [&](const Reader& a, const Reader& b) {
        if (!a.ticket != !b.ticket) return !a.ticket;  // not a prompt: short, and nobody should wait for it
        if (order_ == ORDER) return a.ticket < b.ticket;
        if (order_ == SHORTEST) {
            const bool pa = a.passed >= PASSED, pb = b.passed >= PASSED;
            if (pa != pb) return pa;
            if (!pa && a.left != b.left) return a.left < b.left;
            if (!pa) return a.ticket < b.ticket;  // equal ones: the earlier to its end, instead of both late
        }
        return a.at < b.at;
    };
    for (const Reader& r : readers_)
        if (!best || before(r, *best)) best = &r;
    return best;
}

void CardGate::acquire(int slot) {
    std::unique_lock<std::mutex> l(mu_);
    Prompt& p = prompt_[slot];
    readers_.push_back({slot, p.ticket, p.left, ++waits_, p.passed});
    cv_.notify_all();
    cv_.wait(l, [&] { return !busy_ && next_reader()->slot == slot && (steps_.empty() || credit_ <= 0); });
    readers_.erase(std::find_if(readers_.begin(), readers_.end(), [&](const Reader& r) { return r.slot == slot; }));
    p.passed = 0;
    if (p.ticket && p.left)  // a chunk: the prompts that wait are passed over once more
        for (Reader& r : readers_) ++r.passed, prompt_[r.slot].passed = r.passed;
    busy_ = true;
    last_[slot] = 0;  // it reads now
    mark_ = now_s();
    l.unlock();
    m_.activate();
    m_.use_seq(slot);
}

void CardGate::release(int slot) {
    std::unique_lock<std::mutex> l(mu_);
    earn(now_s());
    last_[slot] = now_s();
    run_tasks(l);
    busy_ = false;
    cv_.notify_all();
}

void CardGate::wait(int slot, const std::function<bool()>& ready) {
    release(slot);
    {
        std::unique_lock<std::mutex> l(mu_);
        last_[slot] = 0;  // it does not write
        while (!ready()) cv_.wait_for(l, sec(0.003));
    }
    acquire(slot);
}

void CardGate::pass(int slot, long left, bool first) {
    {
        std::unique_lock<std::mutex> l(mu_);
        prompt_[slot].left = std::max(1L, left);
        if (first && order_ != SHORTEST) return;
        let_write(l);
        if (readers_.empty()) {  // no other prompt
            l.unlock();
            m_.use_seq(slot);
            return;
        }
        busy_ = false;
        cv_.notify_all();
    }
    acquire(slot);
}

void CardGate::finish(Req* r, std::exception_ptr e) {
    r->err = e;
    r->done = true;
    if (r->g) last_[r->slot] = e ? 0 : now_s();
    cv_.notify_all();
}

void CardGate::run_tasks(std::unique_lock<std::mutex>& l) {
    while (!tasks_.empty()) {
        Req* r = tasks_.front();
        tasks_.pop_front();
        l.unlock();
        std::exception_ptr e;
        try {
            m_.use_seq(r->slot);
            (*r->f)();
        } catch (...) {
            e = std::current_exception();
        }
        l.lock();
        finish(r, e);
    }
}

void CardGate::run(int slot, const std::function<void()>& f) {
    Req r;
    r.slot = slot;
    r.f = &f;
    std::unique_lock<std::mutex> l(mu_);
    tasks_.push_back(&r);
    cv_.wait(l, [&] { return r.done || !busy_; });
    if (!r.done) {
        busy_ = true;
        l.unlock();
        m_.activate();
        l.lock();
        run_tasks(l);
        busy_ = false;
        cv_.notify_all();
    }
    if (r.err) std::rethrow_exception(r.err);
}

// between two layers of a prompt chunk, on the thread that reads it
void CardGate::layer() {
    std::unique_lock<std::mutex> l(mu_);
    let_write(l);
}

// the card is held by a prompt that can wait here: the steps the writers have earned
void CardGate::let_write(std::unique_lock<std::mutex>& l) {
    run_tasks(l);
    earn(now_s());
    while (credit_ > 0) {
        if (steps_.empty()) {
            if (!coming()) break;
            cv_.wait_for(l, sec(0.0005));
            continue;
        }
        const double t0 = now_s();
        serve(l);
        st_.between++;
        credit_ -= now_s() - t0;
    }
    mark_ = now_s();
}

int CardGate::step(Generator& g, std::vector<int>& out) {
    Req r;
    r.slot = g.slot;
    r.g = &g;
    r.out = &out;
    const size_t n0 = out.size();
    std::unique_lock<std::mutex> l(mu_);
    steps_.push_back(&r);
    cv_.notify_all();
    while (!r.done) {
        if (busy_ || !(readers_.empty() || credit_ > 0)) {
            cv_.wait(l);
            continue;
        }
        busy_ = true;
        if (join_) {  // the others' next steps, if they are about to come
            while (coming()) cv_.wait_for(l, sec(0.0002));
        }
        l.unlock();
        m_.activate();
        l.lock();
        const double t0 = now_s();
        serve(l);
        if (credit_ > 0) credit_ = std::max(0.0, credit_ - (now_s() - t0));
        run_tasks(l);
        busy_ = false;
        cv_.notify_all();
    }
    if (r.err) std::rethrow_exception(r.err);
    return (int)(out.size() - n0);
}

// NEO_GATE_LOG=file: a line for every step: its start and the ms of planning (with drafts), step and finishing, then each conversation's rows
static void log_step(double t0, double t1, double t2, double t3, const std::vector<int>& cols) {
    static FILE* const f = getenv("NEO_GATE_LOG") ? fopen(getenv("NEO_GATE_LOG"), "a") : nullptr;
    if (!f) return;
    fprintf(f, "%.3f %.3f %.3f %.3f", t0 * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3);
    for (int c : cols) fprintf(f, " %d", c);
    fputc('\n', f);
    fflush(f);
}

void CardGate::serve(std::unique_lock<std::mutex>& l) {
    double tp = now_s();
    std::vector<Req*> rs;
    while (!steps_.empty() && (rs.empty() || join_)) {
        rs.push_back(steps_.front());
        steps_.pop_front();
    }
    l.unlock();
    auto done = [&](Req* r, std::exception_ptr e) {
        l.lock();
        st_.steps++;
        finish(r, e);
        l.unlock();
    };
    std::vector<Req*> lone, join;
    for (Req* r : rs) {
        try {
            m_.use_seq(r->slot);
            r->g->step_plan();
            const int n = r->g->step_columns();
            (n >= 2 && n <= 8 ? join : lone).push_back(r);
        } catch (...) {
            done(r, std::current_exception());
        }
    }
    auto alone = [&](Req* r) {
        std::exception_ptr e;
        const double t1 = now_s();
        double t2 = t1;
        const int n = r->g->step_columns();
        try {
            m_.use_seq(r->slot);
            r->g->step_run();
            t2 = now_s();
            r->g->step_finish(*r->out);
        } catch (...) {
            e = std::current_exception();
        }
        log_step(tp, t1, t2, now_s(), {n});
        tp = now_s();
        done(r, e);
    };
    for (Req* r : lone) alone(r);
    for (size_t i = 0; i < join.size();) {
        int cols = 0;
        std::vector<Req*> now;
        while (i < join.size() && cols + join[i]->g->step_columns() <= m_.most_columns()) {
            cols += join[i]->g->step_columns();
            now.push_back(join[i++]);
        }
        if (now.size() == 1) {
            alone(now[0]);
            continue;
        }
        std::exception_ptr e;
        const double t1 = now_s();
        std::vector<int> each;
        for (Req* r : now) each.push_back(r->g->step_columns());
        try {
            std::vector<Seg> segs;
            for (Req* r : now) segs.push_back(r->g->step_seg());
            m_.forward_segs(segs);
        } catch (...) {
            e = std::current_exception();
        }
        const double t2 = now_s();
        for (Req* r : now) {
            std::exception_ptr x = e;
            if (!x) {
                try {
                    m_.use_seq(r->slot);
                    r->g->step_finish(*r->out);
                } catch (...) {
                    x = std::current_exception();
                }
            }
            done(r, x);
        }
        log_step(tp, t1, t2, now_s(), each);
        tp = now_s();
        l.lock();
        st_.joined++;
        st_.shared += (long)now.size();
        l.unlock();
    }
    l.lock();
}

}  // namespace neo
