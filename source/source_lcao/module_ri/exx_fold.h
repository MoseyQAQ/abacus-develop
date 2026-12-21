#ifndef ABACUS_EXX_FOLD_H
#define ABACUS_EXX_FOLD_H

#include <RI/global/Array_Operator.h>
#include <RI/global/MPI_Wrapper.h>
#include <RI/ri/LRI.h>
#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace exx_ions
{
struct FoldStats
{
    std::size_t raw = 0;
    std::size_t keys = 0;
    std::size_t multiple = 0;
    std::size_t largest = 0;
    std::size_t kept = 0;
    std::size_t bytes = 0;

    void report(const MPI_Comm& comm, const std::string& name) const
    {
        std::size_t sums[] = {raw, keys, multiple, kept, bytes};
        std::size_t peak = largest;
        RI::MPI_Wrapper::mpi_reduce(sums, 5, MPI_SUM, 0, comm);
        RI::MPI_Wrapper::mpi_reduce(peak, MPI_MAX, 0, comm);
        if (RI::MPI_Wrapper::mpi_get_rank(comm) == 0)
        {
            std::cout << " EXX fold " << name << " raw=" << sums[0] << " keys=" << sums[1]
                      << " multiple=" << sums[2] << " max_images=" << peak << " kept=" << sums[3]
                      << " tensor_bytes=" << sums[4] << std::endl;
        }
    }
};

template<class Atom, class Cell, class Scalar>
struct FoldedBlocks
{
    using Key = std::pair<Atom, Cell>;
    using Row = std::map<Key, RI::Tensor<Scalar>>;
    using Weights = std::map<Key, Scalar>;
    std::map<Atom, Row> blocks;
    std::map<Atom, Weights> weights;
    FoldStats stats;
};

// 每个中心的所有真实像必须在同一进程。行内按原 map 顺序求和，不能改写拟合缓存。
// 应力的单像保留原张量及真实位移，多像累加加权矩后用单位权重。
template<class Atom, class Cell, class Scalar, class Weight>
FoldedBlocks<Atom,Cell,Scalar> fold_images(
    const std::map<Atom, std::map<std::pair<Atom,Cell>, RI::Tensor<Scalar>>>& images,
    const Cell& period, double threshold, bool stress, const Weight& weight)
{
    using namespace RI::Array_Operator;
    using Result = FoldedBlocks<Atom,Cell,Scalar>;
    using Key = typename Result::Key;
    using Row = typename Result::Row;
    using Entry = typename std::map<Atom,Row>::value_type;
    using Tensor = RI::Tensor<Scalar>;
    struct Sum
    {
        Tensor value;
        Scalar factor = Scalar(1);
        std::size_t count = 0;
    };
    std::vector<const Entry*> rows;
    for (const Entry& row : images) rows.push_back(&row);
    std::vector<Row> kept(rows.size());
    std::vector<typename Result::Weights> weights(rows.size());
    std::vector<FoldStats> counts(rows.size());
    int valid = 1;
#pragma omp parallel for schedule(dynamic) reduction(&:valid)
    for (std::size_t n = 0; n < rows.size(); ++n)
    {
        const Entry& row = *rows[n];
        FoldStats& stats = counts[n];
        stats.raw = row.second.size();
        std::map<Key,Sum> sums;
        for (const typename Row::value_type& image : row.second)
        {
            const Key key{image.first.first, image.first.second % period};
            Sum& sum = sums[key];
            const Scalar factor = stress ? weight(row.first,image.first) : Scalar(1);
            if (++sum.count == 1)
            {
                sum.value = image.second;
                sum.factor = factor;
                continue;
            }
            if (!RI::same_shape(sum.value,image.second))
            {
                valid = 0;
                continue;
            }
            if (sum.count == 2)
            {
                // 首项与原始积分共享内存。仅在遇到第二项时分配独立结果。
                sum.value = sum.value * sum.factor;
                sum.factor = Scalar(1);
            }
            Scalar* dst = sum.value.ptr();
            const Scalar* src = image.second.read_ptr();
            for (std::size_t k = 0; k < image.second.storage_size(); ++k)
                dst[k] += src[k] * factor;
        }
        stats.keys = sums.size();
        for (const typename std::map<Key,Sum>::value_type& item : sums)
        {
            const Sum& sum = item.second;
            stats.multiple += sum.count > 1;
            stats.largest = std::max(stats.largest, sum.count);
            if (!RI::MaxBlockFilter<Scalar>::weighted(sum.value,sum.factor,threshold)) continue;
            kept[n].emplace_hint(kept[n].end(),item.first,sum.value);
            if (stress) weights[n].emplace_hint(weights[n].end(),item.first,sum.factor);
            ++stats.kept;
            stats.bytes += sizeof(Scalar)*sum.value.storage_size();
        }
    }
    if (!valid) throw std::invalid_argument("Inconsistent EXX periodic image dimensions");
    Result result;
    for (std::size_t n = 0; n < rows.size(); ++n)
    {
        const FoldStats& stats = counts[n];
        result.stats.raw += stats.raw;
        result.stats.keys += stats.keys;
        result.stats.multiple += stats.multiple;
        result.stats.largest = std::max(result.stats.largest,stats.largest);
        result.stats.kept += stats.kept;
        result.stats.bytes += stats.bytes;
        if (kept[n].empty()) continue;
        result.blocks.emplace(rows[n]->first,std::move(kept[n]));
        if (stress) result.weights.emplace(rows[n]->first,std::move(weights[n]));
    }
    return result;
}
}
#endif
