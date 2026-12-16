// Project Neo: several conversations on one card (ModelOptions::slots). Who runs next.
//
// Every conversation has its own thread (a request), its own Generator and its own state on the card; the model's weights and
// work buffers are one. The gate hands the card out:
//
//   - A writing conversation asks for a step (step()). Whoever holds the card runs the steps that are waiting: the first
//     thread that finds the card free, or the thread that is reading a prompt, between two layers of its chunk
//     (Model::on_layer). So a prompt never holds the writers up for longer than one of its layers, and it is read in the
//     same chunks, with the same results and (but for the time the writers take) at the same speed as alone.
//   - A prompt takes the card chunk by chunk. While others write, it gives them `share` ms of steps for each ms it read (the
//     balance setting). When several prompts wait, the order setting says whose chunk is next: TURNS, one chunk each in turn;
//     SHORTEST, the prompt with the least left to read (one that was passed over PASSED times gets a chunk all the same);
//     ORDER, the one that came first, until it is read. In every one of them the writers run between the layers.
//   - With join on, steps that wait together run as one step of the model (Model::forward_segs).
//
// Nothing here changes what a conversation computes: its windows, its chunks and their arithmetic are those it has alone.
// One slot: there is no gate.
#pragma once
#include "gen.h"

#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <vector>

namespace neo {

class CardGate {
public:
    CardGate(Model& m, int slots);
    ~CardGate();
    enum Order { TURNS = 0, SHORTEST = 1, ORDER = 2 };
    static constexpr int PASSED = 8;
    // a prompt is about to be read: from now on slot's acquire() is that prompt's, until end_prompt
    void begin_prompt(int slot);
    void end_prompt(int slot);
    // the card for this thread alone, with slot's conversation current; a prompt waits for its place among the others, any
    // other job goes first
    void acquire(int slot);
    void release(int slot);
    // between two chunks of a prompt with `left` tokens still to read: another prompt may go first. first: it has only looked what
    // it can reuse, and reads its first chunk now, unless the order needs to know what is left to choose
    void pass(int slot, long left, bool first = false);
    // gives the card back until ready() (looked at every few ms), then takes it again
    void wait(int slot, const std::function<bool()>& ready);
    // one step of g's conversation; as Generator::step
    int step(Generator& g, std::vector<int>& out);
    // f with slot's conversation current, as soon as the card is between two layers or steps; f must be short and must
    // not need the large workspace
    void run(int slot, const std::function<void()>& f);
    // ms of writing for each ms of reading, while both are wanted (the balance setting)
    void set_share(double s);
    void set_order(int o);
    void set_join(bool on) { join_ = on; }
    // for the page and /metrics: steps run, conversations in them, steps run between a chunk's layers
    struct Stats { long steps = 0, joined = 0, shared = 0, between = 0; };
    Stats stats();

private:
    struct Req {
        int slot = 0;
        Generator* g = nullptr;  // a step, or
        std::vector<int>* out = nullptr;
        const std::function<void()>* f = nullptr;  // a short task
        bool done = false;
        std::exception_ptr err;
        double ms = 0;
    };
    struct Reader {
        int slot;
        long ticket;      // when its prompt came (0: not a prompt)
        long left;        // tokens to read, as far as known
        long at;          // when it began to wait for this chunk
        int passed = 0;   // chunks of later or longer prompts it has waited for
    };
    const Reader* next_reader() const;
    void layer();
    void let_write(std::unique_lock<std::mutex>& l);
    void serve(std::unique_lock<std::mutex>& l);       // runs waiting steps (one, or with join all of them); the card is held
    void run_tasks(std::unique_lock<std::mutex>& l);
    void finish(Req* r, std::exception_ptr e);
    bool coming() const;  // a conversation that has just had a step will ask for the next one in a moment
    bool writers() const { return !steps_.empty() || coming(); }
    void earn(double now);

    Model& m_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool busy_ = false;       // a thread has the card
    std::vector<Reader> readers_;  // waiting for the card with a prompt (or another long job)
    struct Prompt { long ticket = 0, left = 0; int passed = 0; };
    std::vector<Prompt> prompt_;   // per slot: the prompt it reads (ticket 0: none)
    long tickets_ = 0, waits_ = 0;
    int order_ = TURNS;
    std::deque<Req*> steps_, tasks_;
    std::vector<double> last_;  // per slot: when its last step (or its prompt) was finished; 0: it does not write
    double share_ = 0.6, credit_ = 0, mark_ = 0;
    bool join_ = false;
    Stats st_;
};

}  // namespace neo
