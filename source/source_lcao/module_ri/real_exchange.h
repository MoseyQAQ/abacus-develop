#ifndef ABACUS_LCAO_REAL_EXCHANGE_H
#define ABACUS_LCAO_REAL_EXCHANGE_H

#include <RI/physics/Exx.h>

#if defined(__GPU_RI) && defined(__DDLA_RI) && defined(RI_REAL_BLOCK_REDUCTION)
namespace exx_real
{
using RI::RealBlock::Map;
using RI::RealBlock::RealMap;
using RI::RealBlock::Scalar;
using Selection = std::tuple<std::set<int>,std::set<int>>;

// 与 Exx_Post_2D::cal_energy 相同的键交集、共轭方向和累加次序。
// D 使用未筛选的完整值，实数 H 不需要先展开成复数块。
inline Scalar local_energy(const Map& density, const RealMap& h)
{
    using Row = RealMap::value_type;
    std::vector<const Row*> rows;
    for (const auto& row : h) rows.push_back(&row);
    std::vector<std::vector<Scalar>> products(rows.size());
#pragma omp parallel for schedule(dynamic) if(rows.size() >= 8)
    for (std::size_t r = 0; r < rows.size(); ++r)
    {
        const auto& row = *rows[r];
        auto d = density.find(row.first);
        if (d == density.end()) continue;
        products[r].reserve(row.second.size());
        for (const auto& item : row.second)
        {
            const auto found = d->second.find(item.first);
            if (found == d->second.end()) continue;
            const auto& block = found->second;
            assert(block.data->size() == item.second.data->size());
            Scalar dot = 0;
            for (std::size_t n = 0; n < block.data->size(); ++n)
                dot += std::conj(block.ptr()[n]) * item.second.ptr()[n];
            products[r].push_back(dot);
        }
    }
    Scalar energy = 0;
    for (const auto& row : products)
        for (const auto& value : row) energy += value;
    return energy;
}

template<class Exchange, class Blocks>
bool deliver(Exchange&, const std::string&, const Selection&, Blocks&)
{
    return false;
}

// 只在有完整 D 副本、按中心分配的多卡路径使用。临时标签不改写其他自旋的视图。
inline bool deliver(RI::Exx<int,int,3,Scalar>& exx, const std::string& suffix,
                    const Selection& required, Map& output)
{
    using Label = RI::Label::ab;
    using Cell = RI::RealBlock::Cell;
    auto& lri = exx.lri;
    const std::string key = "Ds_" + suffix;
    if (!RI::RealBlock::supported(RI::MPI_Wrapper::mpi_get_size(exx.mpi_comm))) return false;
    const bool supported = lri.data_pool.at(key).split_centres && lri.cal_mode == RI::LRI_Cal_Mode::GPU
        && !exx.flag_finish.Ds_delta && typeid(*lri.filter_atom) == typeid(RI::Filter_Atom<int,RI::RealBlock::Key>)
        && typeid(*lri.parallel) == typeid(RI::Parallel_LRI_Equally<int,int,3,Scalar>);
    if (!RI::GPU_Data::agree_exx(supported,true,exx.mpi_comm)) return false;

    std::unordered_map<Label,std::string> names{{Label::a,"Cs_"},{Label::b,"Cs_"},{Label::a0b0,"Vs_"},
        {Label::a1b1,key},{Label::a1b2,key},{Label::a2b1,key},{Label::a2b2,key}};
    const RI::Data_Pack_Wrapper<int,Cell,Scalar> data(lri.data_pool,names);
    RealMap local;
    exx.Hs.clear();
    {
        RI::GPU_Backend::Context context(exx.mpi_comm);
        if (!RI::GPU_Data::try_real_exx(lri.period,data,exx.Hs,Scalar(1),context.queue(),exx.mpi_comm,&local))
            return false;
    }
    Scalar energy = local_energy(exx.post_2D.saves.at(key),local);
    RI::MPI_Wrapper::mpi_allreduce(energy,MPI_SUM,exx.mpi_comm);
    if (!RI::RealBlock::distribute(exx.mpi_comm,local,output,exx.atoms_pos.size(),exx.period,required))
        return false;
    exx.energy = energy;
    return true;
}
} // namespace exx_real
#endif

#endif // ABACUS_LCAO_REAL_EXCHANGE_H
