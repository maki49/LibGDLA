#include <gdla/contractions/detail/periodic_local_exchange.hpp>

namespace gdla::contractions::periodic_detail {
namespace {

// A directory entry is visited once per connected C block. Look up
// the owner and its small consumer set together. Use a direct index
// for reasonably full Gamma-point tables, a sparse one otherwise.
struct Readers {
    int owner = -1;
    std::vector<int> peers;
    void add(int rank) {
        if (std::find(peers.begin(), peers.end(), rank) == peers.end()) peers.push_back(rank);
    }
};

class BlockLinks {
    std::size_t stride = 0;
    std::vector<Readers> dense;
    std::unordered_map<Key, Readers, KeyHash> sparse;
    std::size_t offset(const Key& k) const {
        return static_cast<std::size_t>(k[0])*stride + k[1];
    }
public:
    BlockLinks(Cell period, const Basis& ao, const Directory& owners) {
        const auto n = ao.size();
        if (period == Cell{1,1,1} && n && ao.begin()->first == 0 &&
            std::size_t(ao.rbegin()->first) == n-1 && n <= 2*owners.size()/n) {
            stride = n;
            dense.resize(n*n);
        } else sparse.reserve(owners.size());
        for (const auto& [k,r] : owners) {
            auto& entry = stride ? dense.at(offset(k)) : sparse[k];
            entry.owner = r;
        }
    }
    Readers& at(const Key& k) {
        return stride ? dense.at(offset(k)) : sparse.at(k);
    }
    int owner(const Key& k) const {
        if (stride) return dense.at(offset(k)).owner;
        const auto it = sparse.find(k);
        return it == sparse.end() ? -1 : it->second.owner;
    }
};

struct Delivery {
    Key key;
    int from, to;
    std::size_t words;
};

// Every rank sees the same directories. Cut the stream before either end
// exceeds the packing limit. Even ranks with no work join every round.
void pack(CpuExchangePlan::Route& rounds, const std::vector<Delivery>& edges, int rank, int ranks,
          std::size_t limit, bool forward) {
    std::vector<std::size_t> used(ranks);
    const auto start = rounds.size();
    for (const auto& e : edges) {
        if (rounds.size() == start || e.words > limit - used[e.from] || e.words > limit - used[e.to]) {
            rounds.emplace_back().forward = forward;
            std::fill(used.begin(), used.end(), 0);
        }
        used[e.from] += e.words;
        used[e.to] += e.words;
        if (e.from != rank && e.to != rank) continue;
        auto& round = rounds.back();
        auto& packet = rank == e.from ? round.send[e.to] : round.receive[e.from];
        packet.keys.push_back(e.key);
        packet.words += e.words;
    }
}

struct Run { CpuLocalStage::Index begin, end; };

std::vector<Run> local_runs(Stage stage, const std::vector<Term>& terms) {
    using Index = CpuLocalStage::Index;
    // Keep a whole W run together. Close12 outputs in different columns
    // cannot overlap. Group runs by column to reuse output tasks, keeping
    // the original summation order within each column.
    std::vector<Run> runs;
    if (operands(stage).reuse == Reuse::WX) {
        for (Index i = 0; i < terms.size();) {
            const Index first = i++;
            while (i < terms.size() && terms[i].input[1] == terms[first].input[1]) ++i;
            runs.push_back({first, i});
        }
        if (stage == Stage::Close12)
            std::stable_sort(runs.begin(), runs.end(), [&](Run a, Run b) {
                return terms[a.begin].out[1] < terms[b.begin].out[1];
            });
    } else if (!terms.empty()) runs.push_back({0, static_cast<Index>(terms.size())});
    return runs;
}

} // namespace

std::size_t CpuLocalStage::bytes() const {
    std::size_t n = steps.capacity()*sizeof(Step) + tasks.capacity()*sizeof(Task)
                  + panels.capacity()*sizeof(Panel);
    for (const auto& table : keys) n += table.capacity()*sizeof(Key);
    return n + (sources.capacity() + slice_ends.capacity())*sizeof(Index)
             + slices.capacity()*sizeof(Panel) + rows.bytes();
}

bool CpuLocalStage::link(const CpuLocalStage& build, std::size_t limit) {
    if (!ready || !build.ready || oversized || bytes() > limit ||
        keys[0].size() > (limit - bytes()) / sizeof(Index)) return false;
    std::unordered_map<Key, Index, KeyHash> producer;
    producer.reserve(build.tasks.size());
    for (Index i = 0; i < build.tasks.size(); ++i)
        producer.emplace(build.keys[3][build.tasks[i].output], i);
    std::vector<Index> matched;
    matched.reserve(keys[0].size());
    if (matched.capacity() > (limit - bytes()) / sizeof(Index)) return false;
    for (const auto& k : keys[0]) {
        const auto it = producer.find(k);
        if (it == producer.end()) return false;
        matched.push_back(it->second);
    }
    sources = std::move(matched);
    return true;
}

std::size_t CpuLocalStage::Rows::bytes() const {
    return batches.capacity()*sizeof(Batch)
         + (build.capacity() + close.capacity() + slots.capacity())*sizeof(Index);
}

void CpuLocalStage::group_rows(const CpuLocalStage& build,
                               const std::function<RI::Shape_Vector(const Key&)>& shape,
                               std::size_t limit, std::size_t words) {
    if (!link(build, limit)) return;
    const auto count_limit = (limit - bytes()) / sizeof(Index);
    if (tasks.size() > count_limit || build.tasks.size() > (count_limit - tasks.size()) / 2) return;

    struct Row {
        std::vector<Index> build, close;
        std::size_t words = 0;
    };
    std::map<int, Row> by_atom;
    for (Index i = 0; i < build.tasks.size(); ++i) {
        const auto& k = build.keys[3][build.tasks[i].output];
        auto& row = by_atom[k[0]];
        const auto size = std::size_t(count(shape(k)));
        if (size > words - row.words) return;
        row.words += size;
        row.build.push_back(i);
    }
    for (Index i = 0; i < tasks.size(); ++i)
        by_atom.at(keys[3][tasks[i].output][0]).close.push_back(i);

    Rows next;
    next.build.reserve(build.tasks.size());
    next.close.reserve(tasks.size());
    next.slots.resize(build.tasks.size());
    std::size_t used = 0;
    Index slot = 0;
    for (const auto& [atom, row] : by_atom) {
        if (next.batches.empty() || row.words > words - used) {
            next.batches.push_back({});
            slot = 0;
            used = 0;
        }
        used += row.words;
        for (const auto i : row.build) next.slots[i] = slot++;
        next.width = std::max(next.width, slot);
        next.build.insert(next.build.end(), row.build.begin(), row.build.end());
        next.close.insert(next.close.end(), row.close.begin(), row.close.end());
        next.batches.back() = {static_cast<Index>(next.build.size()), static_cast<Index>(next.close.size()), atom};
    }
    if (next.bytes() > limit - bytes()) return;
    next.ready = true;
    rows = std::move(next);
}

void CpuLocalStage::attach_wx(const CpuLocalStage& build, const CpuLocalStage& first,
                              const CpuLocalStage* preceding, std::size_t limit) {
    if (!first.rows.ready || !link(build, limit)) return;
    const auto& batches = first.rows.batches;
    if (batches.size() > (limit - bytes()) / sizeof(Index)) return;

    // Close21 is ordered by row, Close12 by column. With a shared real
    // LeftCG, do not apply a column before a later row that also writes
    // the same K block. Balanced mirror choices can create cycles.
    std::unordered_set<Key, KeyHash> prior;
    if (preceding && batches.size() > 1) {
        prior.insert(first.keys[3].begin(), first.keys[3].end());
        prior.insert(preceding->keys[3].begin(), preceding->keys[3].end());
    }

    std::vector<Panel> cuts;
    std::vector<Index> ends;
    ends.reserve(batches.size());
    std::size_t panel = 0;
    Index wx = 0, task = 0;
    for (const auto& row : batches) {
        while (wx < keys[0].size() && keys[0][wx][0] <= row.last_atom) {
            const auto& p = panels[panel];
            while (wx < p.wx_end && keys[0][wx][0] <= row.last_atom) ++wx;
            while (task < p.task_end) {
                const auto& k = keys[3][tasks[task].output];
                if (k[preceding ? 1 : 0] > row.last_atom) break;
                if (k[0] > row.last_atom && prior.count(k)) return;
                ++task;
            }
            cuts.push_back({task, wx, p.pack});
            if (wx == p.wx_end) ++panel;
        }
        ends.push_back(static_cast<Index>(cuts.size()));
    }
    if (wx != keys[0].size() || task != tasks.size() ||
        cuts.capacity()*sizeof(Panel) + ends.capacity()*sizeof(Index) > limit - bytes()) return;
    slices = std::move(cuts);
    slice_ends = std::move(ends);
}

void CpuLocalStage::capture(Stage stage, const std::vector<Term>& terms, std::size_t limit,
                            bool combine, std::size_t capacity,
                            const std::function<std::size_t(const Term&)>& wx_size) {
    attempted = true;
    if (terms.size() > limit / sizeof(Step) || terms.size() > UINT32_MAX) return;
    CpuLocalStage next;
    next.steps.resize(terms.size());
    const bool wx = operands(stage).reuse == Reuse::WX;
    const int last = wx || stage == Stage::Close22 ? 2 : 1;

    const auto runs = local_runs(stage, terms);
    // Count products per output, then fill its contiguous range directly.
    // Check the budget incrementally and again after shrinking the tables.
    std::size_t remaining = limit - terms.size()*sizeof(Step);
    std::array<std::unordered_map<Key, Index, KeyHash>, 4> ids;
    auto intern = [&](int slot, const Key& k) -> Index {
        auto& keys = next.keys[slot];
        const auto [it, fresh] = ids[slot].try_emplace(k, static_cast<Index>(keys.size()));
        if (fresh) {
            if (remaining < sizeof(Key)) return UINT32_MAX;
            remaining -= sizeof(Key);
            keys.push_back(k);
        }
        return it->second;
    };
    std::vector<Index> task_for;
    Index pos = 0;
    for (std::size_t begin = 0; begin < runs.size();) {
        std::size_t end = begin;
        std::size_t words = 0;
        std::size_t count = 0;
        const auto first_task = next.tasks.size();
        while (end < runs.size()) {
            const auto& run = runs[end];
            const auto& head = terms[run.begin];
            if (wx) {
                const auto n = wx_size(head);
                if (end != begin && (words > capacity || n > capacity - words)) break;
                if (remaining < 2*sizeof(Key)) return;
                remaining -= 2*sizeof(Key);
                next.keys[0].push_back(head.input[0]);
                next.keys[1].push_back(head.input[1]);
                words += n;
            }
            for (auto i = run.begin; i < run.end; ++i) {
                const Index out = intern(3, terms[i].out);
                if (out == UINT32_MAX) return;
                if (out == task_for.size()) task_for.push_back(UINT32_MAX);
                auto& task = task_for[out];
                if (task == UINT32_MAX || task < first_task) {
                    if (remaining < sizeof(Task)) return;
                    remaining -= sizeof(Task);
                    task = static_cast<Index>(next.tasks.size());
                    next.tasks.push_back({out, 0});
                }
                ++next.tasks[task].step_end;
            }
            count += run.end - run.begin;
            ++end;
            if (combine ? count >= exx_panel_terms : end - begin >= exx_serial_wx_runs) break;
        }

        // Turn counts into start offsets. As steps are inserted the
        // cursors advance to the exclusive ends retained for replay.
        for (auto i = first_task; i < next.tasks.size(); ++i) {
            auto& cursor = next.tasks[i].step_end;
            const Index size = cursor;
            cursor = pos;
            pos += size;
        }
        for (auto r = begin; r < end; ++r) {
            for (auto i = runs[r].begin; i < runs[r].end; ++i) {
                const auto& t = terms[i];
                const Index a = wx ? static_cast<Index>(r) : intern(0, t.input[0]);
                const Index b = intern(last, t.input[last]);
                if (a == UINT32_MAX || b == UINT32_MAX) return;
                auto& task = next.tasks[task_for[ids[3].at(t.out)]];
                next.steps[task.step_end++] = {a, b};
            }
        }
        if (remaining < sizeof(Panel)) return;
        remaining -= sizeof(Panel);
        if (words > capacity) next.oversized = true;
        const bool pack = wx && words <= capacity && end - begin < count && next.tasks.size() - first_task > 1;
        const auto wx_end = wx ? static_cast<Index>(end) : 0;
        next.panels.push_back({static_cast<Index>(next.tasks.size()), wx_end, pack});
        begin = end;
    }
    for (auto& table : next.keys) table.shrink_to_fit();
    next.tasks.shrink_to_fit();
    next.panels.shrink_to_fit();
    if (next.bytes() > limit) return;
    next.attempted = next.ready = true;
    *this = std::move(next);
}

// Called once at capture in attachment order, after any producers.
void CpuExchangePlan::connect(Stage s, const std::function<RI::Shape_Vector(const Key&)>& shape,
                              std::size_t limit, std::size_t words) {
    auto& close = plan(s);
    if (s == Stage::Close22) close.group_rows(plan(Stage::LeftCG), shape, limit, words);
    if (s == Stage::Close11) close.group_rows(plan(Stage::Pair11), shape, limit, words);
    if (s == Stage::Close21) close.attach_wx(plan(Stage::LeftCG), plan(Stage::Close22), nullptr, limit);
    if (s == Stage::Close12) {
        if (shared_left)
            close.attach_wx(plan(Stage::LeftCG), plan(Stage::Close22), &plan(Stage::Close21), limit);
        else close.link(plan(Stage::RightCG), limit);
    }
}

CpuExchangePlan plan_cpu_exchange(int rank, int ranks, Cell period, const Basis& ao, const Basis& aux,
                                  const Directory& a, const Directory& b, const Directory& v,
                                  const Directory& d, const CpuClosures& active,
                                  const Directory& out, const std::set<Key>& skipped, const Directory* outer,
                                  std::size_t workspace, const std::vector<int>& nodes) {
    CpuExchangePlan plan;
    plan.shared_left = active.left && active.left == active.right;
    const Directory empty;
    BlockLinks readers(period, ao, d), contributors(period, ao, out);
    for (const auto& k : skipped) contributors.at(k).owner = -1;

    // Count each remote X once per consumer, even if both closures can
    // reuse the transfer. Only change ownership when partial K costs less.
    double avoided = 0;
    auto product = [&](Stage build, const Directory& x, std::initializer_list<Stage> stages) {
        const bool paired = build == Stage::Pair11;
        const int density = operands(build).varying;
        BlockLinks intermediate(period, ao, x);
        const auto& c = build == Stage::RightCG ? b : a;
        visit_intermediate(build, c, paired ? v : d, paired ? d : empty, period, [&](const Term& t) {
            // The host plan prunes intermediates with no surviving closure.
            const int consumer = intermediate.owner(t.out);
            if (consumer >= 0) readers.at(t.input[density]).add(consumer);
        });
        for (auto stage : stages) {
            if (stage == Stage::Close22 && !active.close22) continue;
            if (stage == Stage::Close21 && !active.close21) continue;
            if (stage == Stage::Close12 && build == Stage::LeftCG && !plan.shared_left) continue;
            visit_loop3(stage, a, b, v, d, x, empty, period, [&](const Term& t) {
                auto& output = contributors.at(t.out);
                if (output.owner < 0) return;
                auto& input = intermediate.at(t.input[0]);
                output.add(input.owner);
                if (input.owner != output.owner) input.add(output.owner);
            });
        }
        for (const auto& [k,r] : x) {
            const auto n = intermediate.at(k).peers.size();
            const int center = paired ? k[1] : k[0];
            avoided += double(n) * ao.at(k[0]) * ao.at(k[1]) * aux.at(center);
        }
    };
    if (active.left) product(Stage::LeftCG, *active.left, {Stage::Close22, Stage::Close21, Stage::Close12});
    if (active.right && !plan.shared_left) product(Stage::RightCG, *active.right, {Stage::Close12});
    if (active.pair) product(Stage::Pair11, *active.pair, {Stage::Close11});

    // Fan out D from the first recipient on a remote node. Reduce K
    // in the opposite direction. Relays already need the block, so this
    // changes the path of a delivery without adding replicas or edges.
    std::vector<Delivery> send_d, send_k, local_d, local_k;
    std::vector<int> relay(ranks);
    std::vector<std::size_t> traffic(ranks);
    std::vector<std::size_t> density(ranks), partials(ranks), trace(ranks);
    std::size_t largest = 0;
    double partial = 0;
    auto route = [&](const Directory& owners, BlockLinks& participants, bool output) {
        for (const auto& [k, home] : owners) {
            auto& peers = participants.at(k).peers;
            if (peers.empty()) continue;
            const auto words = ao.at(k[0]) * ao.at(k[1]);
            int owner = home;
            if (output) {
                for (int p : peers) if (p != home) partials[p] += words;
                if (outer) {
                    const auto it = outer->find(k);
                    if (it == outer->end()) continue;
                    owner = it->second;
                }
            }
            std::sort(peers.begin(), peers.end());
            if (!nodes.empty()) {
                // Rotate the inter-node work among the actual participants,
                // using a stable rank tie-break for each block.
                for (int p : peers) relay[nodes[p]] = -1;
                for (int p : peers) {
                    int& r = relay[nodes[p]];
                    if (r < 0 || traffic[p] < traffic[r]) r = p;
                }
            }
            for (const int peer : peers) {
                if (owner == peer) continue;
                if (!output) density[peer] += words;
                else if (outer) trace[peer] += words;
                largest = std::max(largest, words);
                int root = owner;
                if (!nodes.empty() && nodes[owner] != nodes[peer]) {
                    const int r = relay[nodes[peer]];
                    if (r == peer) traffic[peer] += words;
                    else root = r;
                }
                if (output) {
                    partial += words;
                    auto& edges = root == owner ? send_k : local_k;
                    if (outer) edges.push_back({k, root, peer, words});
                    else edges.push_back({k, peer, root, words});
                } else (root == owner ? send_d : local_d).push_back({k, root, peer, words});
            }
        }
    };
    route(d, readers, false);
    route(out, contributors, true);
    if (partial >= avoided) return plan;
    // Release inner D replicas before receiving the outer density.
    // Partial output blocks survive both phases.
    auto spare = workspace;
    for (int r = 0; r < ranks; ++r) {
        const auto copies = std::max(density[r], trace[r]);
        if (copies >= workspace || partials[r] >= workspace - copies) return plan;
        spare = std::min(spare, workspace - copies - partials[r]);
    }
    if (!spare || largest > spare) return plan;
    plan.stage_words = spare;
    pack(plan.density, send_d, rank, ranks, spare, false);
    pack(plan.density, local_d, rank, ranks, spare, true);
    if (outer) {
        // Reverse the reduction. Each contributor reads the outer tile
        // and contracts its own partial dH, including on relay ranks.
        pack(plan.result, send_k, rank, ranks, spare, false);
        pack(plan.result, local_k, rank, ranks, spare, true);
    } else {
        pack(plan.result, local_k, rank, ranks, spare, false);
        pack(plan.result, send_k, rank, ranks, spare, !local_k.empty());
    }
    return plan;
}

} // namespace gdla::contractions::periodic_detail
