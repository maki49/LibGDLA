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

// Only bindings and scratch space are call-local. Keep the cached
// schedule independent of the values and lifetimes of all operands.
template<class T>
void replay_cpu_products(const CpuLocalStage& schedule, Stage stage,
                         const std::array<std::vector<const RI::Tensor<T>*>, 3>& inputs,
                         const std::vector<RI::Tensor<T>*>& outputs) {
    const int nop = operands(stage).count;
    std::vector<std::vector<double>> real;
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
    const bool reverse = stage == Stage::Close12;
    const auto& second_keys = schedule.input_keys(stage, 1);
    std::size_t first_task = 0;
    std::size_t first_wx = 0;
    for (const auto& batch : schedule.panels) {
        WxPanel<T> panel;
        std::vector<std::vector<T>> packed;
        if (batch.pack) {
            packed.resize(batch.wx_end - first_wx);
            panel.jobs.reserve(packed.size());
            for (auto i = first_wx; i < batch.wx_end; ++i)
                panel.jobs.push_back({inputs[0][i], inputs[1][i], &packed[i - first_wx]});
        }
        run_cpu_tasks(panel, reverse, true, batch.task_end - first_task,
                      [&](std::size_t offset, ProductScratch<T>& scratch, ProductScratch<T>&) {
            const auto ti = first_task + offset;
            const auto& task = schedule.tasks[ti];
            auto& out = *outputs[task.output];
            const auto begin = ti ? schedule.tasks[ti-1].step_end : 0;
            for (auto i = begin; i < task.step_end; ++i) {
                const auto ids = schedule.steps[i].inputs(stage, task.output);
                const auto* third = nop == 3 ? inputs[2][ids[2]] : nullptr;
                if (batch.pack) {
                    close_wx(reverse, packed[ids[0] - first_wx], *third, out);
                } else {
                    const auto* c = real.empty() ? nullptr : real[ids[0]].data();
                    product<T>(scratch, stage, second_keys[ids[1]], *inputs[0][ids[0]],
                               *inputs[1][ids[1]], third, out, nullptr, nullptr, c);
                }
            }
        });
        first_task = batch.task_end;
        first_wx = batch.wx_end;
    }
}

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
