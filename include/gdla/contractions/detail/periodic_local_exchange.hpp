// Owner-local CPU closures for exchange and its signed derivatives.
#ifndef GDLA_PERIODIC_LOCAL_EXCHANGE_HPP
#define GDLA_PERIODIC_LOCAL_EXCHANGE_HPP

#include "periodic_loop3_core.hpp"
#include <functional>

namespace gdla::contractions::periodic_detail {

// The seven owner-local EXX stages need only two independent input
// indices per product. Tasks own disjoint outputs within each panel.
// No tensor pointers or packed values survive an invocation.
struct CpuLocalStage {
    using Index = std::uint32_t;
    struct Step {
        Index first, second;
        std::array<Index, 3> inputs(Stage stage, Index output) const {
            if (stage == Stage::Pair11) return {first, second, second}; // D and W share a key
            if (stage == Stage::Close22) return {first, output, second}; // W is the output key
            if (operands(stage).reuse == Reuse::WX) return {first, first, second}; // X and W run together
            return {first, second, 0};
        }
    };
    struct Task { Index output, step_end; };
    struct Panel { Index task_end, wx_end; bool pack; };
    std::array<std::vector<Key>, 4> keys;
    std::vector<Step> steps;
    std::vector<Task> tasks;
    std::vector<Panel> panels;
    bool attempted = false, ready = false;
    bool oversized = false;
    // Closure input index -> producer task. The two stages intern keys
    // independently and need not use the same order or even the same subset.
    std::vector<Index> sources;

    // A producer and its closure have the same first atom. Keep whole
    // rows together so each output is complete before its inputs expire.
    struct Rows {
        struct Batch { Index build_end, close_end; int last_atom; };
        std::vector<Batch> batches;
        std::vector<Index> build, close, slots;
        Index width = 0;
        bool ready = false;

        std::size_t bytes() const;
    } rows;
    void group_rows(const CpuLocalStage& build, const std::function<RI::Shape_Vector(const Key&)>& shape,
                    std::size_t limit, std::size_t words);

    bool link(const CpuLocalStage& build, std::size_t limit);

    // Extra consumers of LeftCG use the same live rows as Close22.
    // Each cut is a complete W run, even at a row batch boundary.
    std::vector<Panel> slices;
    std::vector<Index> slice_ends;
    void attach_wx(const CpuLocalStage& build, const CpuLocalStage& first,
                   const CpuLocalStage* preceding, std::size_t limit);

    const std::vector<Key>& input_keys(Stage stage, int slot) const {
        if (stage == Stage::Pair11 && slot == 2) return keys[1];
        if (stage == Stage::Close22 && slot == 1) return keys[3];
        return keys[slot];
    }
    std::size_t bytes() const;
    void capture(Stage stage, const std::vector<Term>& terms, std::size_t limit,
                 bool combine, std::size_t capacity,
                 const std::function<std::size_t(const Term&)>& wx_size);
};

// Bind current values for one call, including the optional real-C fast
// path. The full and streamed paths both sum terms in original order.
template<class T>
struct CpuReplay {
    using Tile = RI::Tensor<T>;
    const CpuLocalStage& plan;
    Stage stage;
    std::array<std::vector<const Tile*>, 3> inputs;
    std::vector<std::vector<double>> real;
    std::vector<Tile*> outputs;

    CpuReplay(const CpuLocalStage& p, Stage s) : plan(p), stage(s) {}

    void pack_coefficients() {
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            if (stage == Stage::LeftCG || stage == Stage::RightCG || stage == Stage::Pair11) {
                std::size_t words = (32u << 20) / sizeof(double);
                real.resize(inputs[0].size());
                for (std::size_t i = 0; i < real.size(); ++i)
                    if (!pack_real_tile(*inputs[0][i], real[i], words)) {
                        real.clear();
                        break;
                    }
            }
        }
    }

    void sum(std::size_t ti, Tile& out, ProductScratch<T>& scratch,
             const std::vector<std::vector<T>>& packed, std::size_t first_wx) const {
        const auto& task = plan.tasks[ti];
        const auto& second_keys = plan.input_keys(stage, 1);
        const auto begin = ti ? plan.tasks[ti-1].step_end : 0;
        for (auto i = begin; i < task.step_end; ++i) {
            const auto ids = plan.steps[i].inputs(stage, task.output);
            const auto* third = operands(stage).count == 3 ? inputs[2][ids[2]] : nullptr;
            if (!packed.empty()) {
                close_wx(stage == Stage::Close12, packed[ids[0] - first_wx], *third, out);
            } else {
                const auto* c = real.empty() ? nullptr : real[ids[0]].data();
                product<T>(scratch, stage, second_keys[ids[1]], *inputs[0][ids[0]],
                           *inputs[1][ids[1]], third, out, nullptr, nullptr, c);
            }
        }
    }

    // Products accumulate into their destination. Only recycle storage
    // of the exact length, never the contents of a previous contraction.
    static void reset_tile(Tile& t, const RI::Shape_Vector& shape) {
        const auto n = std::size_t(count(shape));
        if (!t.data || t.data->size() != n) {
            t = Tile(shape);
        } else {
            t.shape = shape;
            std::fill_n(t.ptr(), n, T{});
        }
    }

    using Shape = std::function<RI::Shape_Vector(const Key&)>;
    void run_rows(const CpuReplay& build, const Shape& shape, std::vector<CpuReplay>& followers) {
        const auto& rows = plan.rows;
        std::vector<Tile> live(rows.width);
        auto bind = [&](CpuReplay& consumer) {
            auto& x = consumer.inputs[0];
            x.reserve(consumer.plan.sources.size());
            for (auto source : consumer.plan.sources) x.push_back(&live[rows.slots[source]]);
        };
        bind(*this);
        for (auto& consumer : followers) bind(consumer);
        auto dims = [&](std::size_t index) {
            const auto& task = build.plan.tasks[rows.build[index]];
            return shape(build.plan.keys[3][task.output]);
        };
        std::size_t first_build = 0;
        std::size_t first_close = 0;
        for (std::size_t i = 0; i < rows.batches.size(); ++i) {
            const auto& batch = rows.batches[i];
            auto prepare = [&](std::size_t offset, ProductScratch<T>& scratch) {
                const auto ti = rows.build[first_build + offset];
                reset_tile(live[offset], dims(first_build + offset));
                build.sum(ti, live[offset], scratch, {}, 0);
            };
            run_cpu_tasks<T>(true, batch.build_end - first_build, prepare, batch.close_end - first_close,
                            [&](std::size_t offset, ProductScratch<T>& scratch, ProductScratch<T>&) {
                const auto ti = rows.close[first_close + offset];
                sum(ti, *outputs[plan.tasks[ti].output], scratch, {}, 0);
            });
            for (const auto& consumer : followers) {
                const auto& p = consumer.plan;
                const auto begin = i ? p.slice_ends[i-1] : 0;
                consumer.run_panels(p.slices, begin, p.slice_ends[i], nullptr, nullptr);
            }
            // Release mismatched and unused slots before allocating any
            // new tile. Kept slots already count against the next budget.
            if (i + 1 < rows.batches.size()) {
                const auto next = rows.batches[i+1].build_end;
                for (std::size_t j = 0; j < batch.build_end - first_build; ++j) {
                    const auto k = batch.build_end + j;
                    if (k >= next || live[j].data->size() != std::size_t(count(dims(k))))
                        live[j].data.reset();
                }
            }
            first_build = batch.build_end;
            first_close = batch.close_end;
        }
        inputs[0].clear();
        for (auto& consumer : followers) consumer.inputs[0].clear();
    }

    // Each RightCG result Y belongs to exactly one reversed W run.
    // Form Y and pack W*Y on the same worker, retaining only the packed
    // panel until all its output tasks finish. Other stages read X normally.
    void run_panels(const std::vector<CpuLocalStage::Panel>& panels, std::size_t begin, std::size_t end,
                    const CpuReplay* right, const Shape* shape) const {
        std::size_t first_task = begin ? panels[begin-1].task_end : 0;
        std::size_t first_wx = begin ? panels[begin-1].wx_end : 0;
        for (auto p = begin; p < end; ++p) {
            const auto& batch = panels[p];
            std::vector<std::vector<T>> packed;
            if (batch.pack || right) packed.resize(batch.wx_end - first_wx);
            auto prepare = [&, y = Tile{}](std::size_t offset, ProductScratch<T>& scratch) mutable {
                const auto i = first_wx + offset;
                if (right) {
                    reset_tile(y, (*shape)(plan.keys[0][i]));
                    right->sum(plan.sources[i], y, scratch, {}, 0);
                    pack_wx(true, y, *inputs[1][i], scratch.temporary, packed[offset]);
                } else {
                    pack_wx(stage == Stage::Close12, *inputs[0][i], *inputs[1][i],
                            scratch.temporary, packed[offset]);
                }
            };
            run_cpu_tasks<T>(true, packed.size(), prepare, batch.task_end - first_task,
                            [&](std::size_t offset, ProductScratch<T>& scratch, ProductScratch<T>&) {
                const auto ti = first_task + offset;
                sum(ti, *outputs[plan.tasks[ti].output], scratch, packed, first_wx);
            });
            first_task = batch.task_end;
            first_wx = batch.wx_end;
        }
    }
};

// Derivatives use subsets of the four closures and can differentiate
// either coefficient. Close21 and Close22 share the same left product.
struct CpuClosures {
    const Directory* left = nullptr;
    const Directory* right = nullptr;
    const Directory* pair = nullptr;
    bool close21 = false;
    bool close22 = false;
};

// The outer (unscreened) density can have different support, ownership
// and values from the density used to build the intermediates.
template<class T>
T trace_block(const RI::Tensor<T>& d, const RI::Tensor<T>& h) {
    T part{};
    for (int i = 0, n = count(h.shape); i < n; ++i) {
        if constexpr (std::is_same_v<T, double>) part += d.ptr()[i] * h.ptr()[i];
        else part += std::conj(d.ptr()[i]) * h.ptr()[i];
    }
    return part;
}

template<class T>
struct CpuForceTrace {
    const Store<T>& outer;
    int end;
    std::map<int, T> partial;
    bool materialized = false; // A signed subset fell back to output ownership.
};

// A rank needs a D block at most once across LeftCG, RightCG and Pair11.
// Conversely, it sends one sum per K block across all four closures.
// The plan owns only keys. D, partial K and packing buffers live for one call.
struct CpuExchangePlan {
    struct Packet {
        std::vector<Key> keys;
        std::size_t words = 0;
    };
    struct Round {
        std::map<int, Packet> send, receive;
        bool forward = false; // Read the first hop's result, not the input.
    };
    using Route = std::vector<Round>;
    Route density, result;
    std::array<CpuLocalStage, gw_stages.size()> stages;
    std::size_t stage_words = 0;
    bool shared_left = false;

    CpuLocalStage& plan(Stage s) { return stages[static_cast<std::size_t>(s)]; }
    void connect(Stage s, const std::function<RI::Shape_Vector(const Key&)>& shape,
                 std::size_t limit, std::size_t words);
};

CpuExchangePlan plan_cpu_exchange(int rank, int ranks, Cell period, const Basis& ao, const Basis& aux,
                                  const Directory& a, const Directory& b, const Directory& v,
                                  const Directory& d, const CpuClosures& active,
                                  const Directory& out, const std::set<Key>& skipped, const Directory* outer,
                                  std::size_t workspace, const std::vector<int>& nodes);

// Both ends traverse the same key order. Validate and allocate before
// posting any messages, then unpack in source-rank order.
template<class T, class Shape>
void exchange_tiles(MPI_Comm comm, Verdict& verdict, const CpuExchangePlan::Route& route,
                    const Shape& shape, const std::map<Key, RI::Tensor<T>>& source,
                    std::map<Key, RI::Tensor<T>>& target, bool sum) {
    for (const auto& round : route) {
        std::map<int, std::vector<T>> send, receive;
        verdict.run([&] {
            for (const auto& [peer, packet] : round.send) {
                auto& buf = send[peer];
                buf.reserve(packet.words);
                for (const auto& k : packet.keys) {
                    const auto& tile = (round.forward ? target : source).at(k);
                    buf.insert(buf.end(), tile.ptr(), tile.ptr() + count(tile.shape));
                }
                if (buf.size() != packet.words) throw std::logic_error("Inconsistent CPU exchange packet");
            }
            for (const auto& [peer, packet] : round.receive) receive[peer].resize(packet.words);
        });
        exchange_packed(comm, verdict, send, receive, sum ? 5 : 4);
        verdict.run([&] {
            for (const auto& [peer, packet] : round.receive) {
                const auto* src = receive.at(peer).data();
                for (const auto& k : packet.keys) {
                    auto [it, fresh] = target.try_emplace(k, shape(k));
                    auto* dst = it->second.ptr();
                    const int n = count(it->second.shape);
                    if (fresh) std::copy_n(src, n, dst);
                    else if (sum) for (int i = 0; i < n; ++i) dst[i] += src[i];
                    else throw std::logic_error("Duplicate CPU density delivery");
                    src += n;
                }
            }
        });
        verdict.agree();
    }
}

} // namespace gdla::contractions::periodic_detail
#endif
