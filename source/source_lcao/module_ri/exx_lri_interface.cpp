#include "exx_lri_interface.h"
#include "hybrid_image_domain.h"
#include "source_base/formatter.h"
#include "source_base/module_out/csr_reader.h"
#include "source_base/parallel_common.h"
#include "source_base/tool_quit.h"
#include "source_cell/unitcell.h"
#include "source_estate/elecstate_lcao.h"
#include "source_estate/module_pot/td_field_manager.h"
#include "source_hamilt/module_xc/xc_functional.h"
#include "source_io/module_hs/hs_sparse_io.h"
#include "source_io/module_hs/restart_exx_csr.h"
#include "source_io/module_parameter/parameter.h"
#include "source_lcao/module_ri/ri_2d_comm.h"
#include "source_lcao/module_ri/ri_util.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <sys/time.h>

namespace
{
bool allow_invariant_mesh_projection(const Input_para& inp)
{
    return inp.symmetry == "0" && inp.esolver_type == "ksdft" && !inp.noncolin && !inp.lspinorb
           && !inp.efield_flag && !inp.dip_cor_flag && !inp.gate_flag && !inp.td_vext && !inp.sc_mag_switch;
}
} // namespace

template <typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::init(
    const MPI_Comm &mpi_comm,
    const UnitCell &ucell,
    const K_Vectors &kv,
    const LCAO_Orbitals &orb,
    const bool use_gpu)
{
    ModuleBase::TITLE("Exx_LRI_Interface","init");
    const std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>> abfs;
    this->exx_ptr->init(
        mpi_comm,
        ucell,
        kv,
        orb,
        abfs,
        use_gpu);
    this->flag_finish.init = true;
}

template <typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::prepare_exx_geometry(
    const Exx_LRI_Interface *source,
    const UnitCell &ucell,
    const K_Vectors &kv,
    const LCAO_Orbitals &orb,
    const Parallel_Blkcyclic &pv,
    const bool use_gpu,
    const bool use_gpu_tables)
{
    const bool unfold = this->exx_ptr->get_info_ri().unfold_hybrid_images;
    const bool share_geometry =
        source && source->flag_finish.ions && !unfold && !source->exx_ptr->get_info_ri().unfold_hybrid_images;
    if (share_geometry)
    {
        this->exx_ptr = source->exx_ptr->make_lr_workspace(ucell, kv);
        this->flag_finish.init = true;
        this->flag_finish.ions = true;
    }
    this->set_gpu(use_gpu);
    if (!share_geometry)
    {
        if (!this->flag_finish.init)
        {
            this->init(MPI_COMM_WORLD, ucell, kv, orb, use_gpu_tables);
        }
        else
        {
            const typename Exx_LRI<Tdata>::CoulombSettings settings =
                RI_Util::update_coulomb_settings(this->exx_ptr->get_info_ri().coulomb_param, ucell, &kv);
            if (settings != this->exx_ptr->coulomb_settings)
            {
                this->exx_ptr->refresh_coulomb(ucell, orb, settings, use_gpu_tables);
            }
        }
        if (unfold && this->exx_ptr->coulomb_settings.count(Conv_Coulomb_Pot_K::Coulomb_Method::Ewald))
        {
            ModuleBase::WARNING_QUIT(
                "Exx_LRI_Interface", "Ewald integrals are already periodized. Use exx_singularity_correction spencer "
                                     "for image-resolved exact exchange.");
        }
        this->cal_exx_ions(ucell);
    }
    this->flag_finish.elec = false;
    this->flag_finish.force = false;
    this->flag_finish.stress = false;
    this->refresh_symmetry(kv, ucell, pv);
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::cal_exx_ions(const UnitCell& ucell, const bool write_cv)
{
    ModuleBase::TITLE("Exx_LRI_Interface","cal_exx_ions");
    if(!this->flag_finish.init)
        { throw std::runtime_error("Exx init unfinished when "+std::string(__FILE__)+" line "+std::to_string(__LINE__)); }
    this->exx_ptr->cal_exx_ions(ucell, write_cv);
    this->flag_finish.ions = true;
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::cal_exx_elec(const std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>& Ds,
                                               const UnitCell& ucell,
                                               const Parallel_Orbitals& pv,
                                               const ModuleSymmetry::Symmetry_rotation* p_symrot)
{
    ModuleBase::TITLE("Exx_LRI_Interface","cal_exx_elec");
    if(!this->flag_finish.init || !this->flag_finish.ions)
        { throw std::runtime_error("Exx init unfinished when "+std::string(__FILE__)+" line "+std::to_string(__LINE__)); }

    this->exx_ptr->cal_exx_elec(Ds, ucell, pv, p_symrot);
    this->flag_finish.elec = true;
}

template <typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::cal_exx_fixed_density(
    const module_dm::DensityMatrix<T, double> &dm,
    const UnitCell &ucell,
    const K_Vectors &kv,
    const Parallel_Orbitals &pv,
    const int nspin)
{
    const bool flag_restart = false;
    const bool mix_density = false;
    const bool allow_projection = false;
    const std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> Ds =
        this->prepare_exx_density(
            dm.get_dmk_vec(), ucell, kv, pv, nspin, flag_restart, nullptr, mix_density, allow_projection);
    const ModuleSymmetry::Symmetry_rotation *rotation =
        this->exx_spacegroup_symmetry && this->exx_ptr->get_info_ri().exx_symmetry_realspace ? &this->symrot_ : nullptr;
    this->cal_exx_elec(Ds, ucell, pv, rotation);
}

template <typename T, typename Tdata>
bool Exx_LRI_Interface<T, Tdata>::try_exx_force_stress(const UnitCell &ucell, bool want_stress)
{
#ifdef RI_GPU_SPARSE_EXX_H
    const size_t channels = this->get_Hexxs().size();
    RI::Exx<int, int, 3, Tdata>& exchange = this->exx_ptr->get();
    const bool distributed = RI::MPI_Wrapper::mpi_get_size(exchange.mpi_comm) > 1;
    // 所有进程先核对需要的导数包，避免一端缺键时另一端已进入集合调用。
    const auto& pool = exchange.lri.data_pool;
    const auto ready_pack = [&](const std::string& key)
    {
        const auto it = pool.find(key);
        return it != pool.end() && (!distributed || it->second.local_derivative);
    };
    const auto geometry = pool.find("Cs_");
    const bool split = geometry != pool.end() && geometry->second.split_centres;
    int ready = this->flag_finish.init && this->flag_finish.ions && this->flag_finish.elec &&
                (channels == 1 || channels == 2) && pool.count("Cs_") && pool.count("Vs_") &&
                exchange.lri.cal_mode == RI::LRI_Cal_Mode::GPU && !exchange.flag_save_result.dHs &&
                exchange.flag_finish.dCs && exchange.flag_finish.dVs &&
                typeid(*exchange.lri.filter_atom) == typeid(RI::Filter_Atom<TA, TAC>) &&
                typeid(*exchange.lri.parallel) == typeid(RI::Parallel_LRI_Equally<TA, int, 3, Tdata>);
    if (want_stress)
    {
        ready &= !exchange.flag_save_result.dHRs && exchange.flag_finish.dCRs && exchange.flag_finish.dVRs;
    }
    for (int a = 0; a < 3; ++a)
    {
        const std::string axis = std::to_string(a) + "_";
        ready &= ready_pack("dCs_" + axis) && ready_pack("dVs_" + axis);
        if (want_stress)
        {
            for (int b = 0; b < 3; ++b)
            {
                const std::string pair = axis + std::to_string(b) + "_";
                ready &= ready_pack("dCRs_" + pair) && ready_pack("dVRs_" + pair);
            }
        }
    }
    for (size_t spin = 0; spin < channels; ++spin)
    {
        const std::string key = "Ds_" + std::to_string(spin);
        ready &= exchange.lri.data_pool.count(key) && exchange.post_2D.saves.count(key);
    }
    if (distributed)
    {
        const int mode = 2 * int(channels) + int(want_stress);
        int states[] = {!ready, split, !split, mode, -mode};
        RI::MPI_Wrapper::allreduce_in_place(states, 5, MPI_MAX, exchange.mpi_comm);
        ready = !states[0] && states[3] == -states[4];
        if (states[1] && (!ready || states[2]))
        {
            throw std::runtime_error("Incomplete distributed EXX gradients, refusing local-only fallback");
        }
    }
    if (!ready)
    {
        return false;
    }
    ModuleBase::timer::start("Exx_LRI_Interface", "try_exx_force_stress");
#ifdef __CUDA
    // 梯度阶段会释放常驻块，此时核对最后一个电子步实际保留数据的进程数。
    if (split)
    {
        int resident[] = {int(bool(geometry->second.resident)), int(bool(pool.at("Vs_").resident))};
        RI::MPI_Wrapper::mpi_reduce(resident, 2, MPI_SUM, 0, exchange.mpi_comm);
        if (RI::MPI_Wrapper::mpi_get_rank(exchange.mpi_comm) == 0)
        {
            std::cout << " EXX resident ranks C_Ct=" << resident[0] << " V=" << resident[1] << std::endl;
        }
    }
#endif
    this->get_force().create(ucell.nat, 3);
    if (want_stress)
    {
        this->get_stress().create(3, 3);
    }
    for (size_t spin = 0; spin < channels; ++spin)
    {
        if (channels == 2 && RI::MPI_Wrapper::mpi_get_rank(exchange.mpi_comm) == 0)
        {
            std::cout << (want_stress ? " EXX Force/Stress spin " : " EXX Force spin ") << spin + 1 << "/2" << std::endl;
        }
        const std::array<std::string, 5> names = {"", "", std::to_string(spin), "", ""};
        RI::GPU_Data::ExxGradient<int, int, 3, Tdata>{exchange, names, want_stress}.evaluate(true, want_stress);
        // 下一次 evaluate 会清空 LibRI 的结果，先累加本通道的贡献。
        for (int a = 0; a < 3; ++a)
        {
            for (const std::pair<const TA, Tdata>& item : exchange.force[a])
            {
                this->get_force()(item.first, a) += std::real(item.second);
            }
            if (!want_stress) continue;
            for (int b = 0; b < 3; ++b)
            {
                this->get_stress()(a, b) += std::real(exchange.stress(a, b));
            }
        }
    }
    const double factor = ExxLriDetail::force_factor(channels);
    this->get_force() *= factor;
    if (distributed)
    {
        RI::MPI_Wrapper::mpi_allreduce(this->get_force().c, 3 * ucell.nat, MPI_SUM, exchange.mpi_comm);
    }
    if (want_stress)
    {
        this->get_stress() *= -factor / ucell.omega * ucell.lat0;
        if (distributed)
        {
            RI::MPI_Wrapper::mpi_allreduce(this->get_stress().c, 9, MPI_SUM, exchange.mpi_comm);
        }
    }
    this->flag_finish.force = true;
    this->flag_finish.stress = want_stress;
    ModuleBase::timer::end("Exx_LRI_Interface", "try_exx_force_stress");
    return true;
#else
    return false;
#endif
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::cal_exx_force(const int& nat)
{
    ModuleBase::TITLE("Exx_LRI_Interface","cal_exx_force");
    if(!this->flag_finish.init || !this->flag_finish.ions)
        { throw std::runtime_error("Exx init unfinished when "+std::string(__FILE__)+" line "+std::to_string(__LINE__)); }
    if(!this->flag_finish.elec)
        { throw std::runtime_error("Exx Hamiltonian unfinished when "+std::string(__FILE__)+" line "+std::to_string(__LINE__)); }

    this->exx_ptr->cal_exx_force(nat);
    this->flag_finish.force = true;
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::cal_exx_stress(const double& omega, const double& lat0)
{
    ModuleBase::TITLE("Exx_LRI_Interface","cal_exx_stress");
    if(!this->flag_finish.init || !this->flag_finish.ions)
        { throw std::runtime_error("Exx init unfinished when "+std::string(__FILE__)+" line "+std::to_string(__LINE__)); }
    if(!this->flag_finish.elec)
        { throw std::runtime_error("Exx Hamiltonian unfinished when "+std::string(__FILE__)+" line "+std::to_string(__LINE__)); }

    this->exx_ptr->cal_exx_stress(omega, lat0);
    this->flag_finish.stress = true;
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::mix_common_density(
    RI_2D_Comm::HybridGaugeComplexDensity& density,
    const UnitCell& ucell,
    const ModuleBase::Vector3<double>& source_A,
    const bool restart)
{
    if (this->exx_ptr->get_info_ri().unfold_hybrid_images)
    {
        if (this->exx_spacegroup_symmetry)
        {
            throw std::invalid_argument("Unfolded hybrid RI requires a full k mesh without space-group reconstruction");
        }
        const K_Vectors& kv = *this->exx_ptr->p_kv;
        const std::array<int, 3> physical_period{{kv.nmp[0], kv.nmp[1], kv.nmp[2]}};
        const ModuleBase::Vector3<double>& k0 = kv.kvec_d.at(0);
        const std::array<double, 3> mesh_origin{{k0.x, k0.y, k0.z}};
        const std::array<double, 3> input_phase = RI_2D_Comm::hybrid_input_phase_per_cell(ucell.latvec, ucell.lat0, source_A);
        RI_2D_Comm::unfold_hybrid_images(density, physical_period,
                                        this->exx_ptr->hybrid_images_period(), mesh_origin, input_phase);
        RI_2D_Comm::mix_common_frame_density(restart, this->mix_common_density_,
                                            this->common_density_layout_, density);
    }
    else
    {
        RI_2D_Comm::mix_hybrid_density(ucell.latvec, ucell.lat0, source_A, restart,
                                     this->mix_common_density_, this->common_density_layout_, density);
    }
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::mix_common_density(
    std::vector<std::map<TA, std::map<TAC, RI::Tensor<double>>>>& density,
    const UnitCell& ucell,
    const ModuleBase::Vector3<double>& source_A,
    const bool restart)
{
    throw std::invalid_argument("sHG EXX density requires complex RI tensors (exx_real_number 0)");
}

template <typename T, typename Tdata>
std::vector<std::map<
    typename Exx_LRI_Interface<T, Tdata>::TA, std::map<typename Exx_LRI_Interface<T, Tdata>::TAC, RI::Tensor<Tdata>>>>
Exx_LRI_Interface<T, Tdata>::prepare_exx_density(
    const std::vector<std::vector<T>> &dmk,
    const UnitCell &ucell,
    const K_Vectors &kv,
    const Parallel_Orbitals &pv,
    const int nspin,
    const bool restart,
    const ModuleBase::Vector3<double> *source_A,
    const bool mix_density,
    const bool allow_projection)
{
    std::vector<std::vector<T>> restored_storage;
    const std::vector<std::vector<T>>* restored = &dmk;
    if (this->exx_spacegroup_symmetry)
    {
        restored_storage = this->symrot_.restore_dm(kv, dmk, pv.para_2d());
        restored = &restored_storage;
    }
    std::vector<const std::vector<T> *> matrices;
    if (source_A == nullptr && mix_density)
    {
        this->mix_DMk_2D.mix(*restored, restart);
        matrices = this->mix_DMk_2D.get_DMk_out();
    }
    else
    {
        matrices.reserve(restored->size());
        for (const std::vector<T> &block : *restored)
        {
            matrices.push_back(&block);
        }
    }
    std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> density = RI_2D_Comm::split_m2D_ktoR<Tdata>(
        ucell, *this->exx_ptr->p_kv, matrices, pv.para_2d(), nspin, this->exx_spacegroup_symmetry);
#if defined(__GPU_RI) && defined(__DDLA_RI)
    const auto& exchange = this->exx_ptr->exx_lri;
    const bool single = RI::MPI_Wrapper::mpi_get_size(exchange.mpi_comm) == 1;
    const auto geometry = exchange.lri.data_pool.find("Cs_");
    const bool distributed = geometry != exchange.lri.data_pool.end() && geometry->second.split_centres;
    if ((nspin == 1 || nspin == 2) && mix_density && source_A == nullptr && !this->exx_spacegroup_symmetry &&
        !this->exx_ptr->get_info_ri().unfold_hybrid_images &&
        exchange.lri.cal_mode == RI::LRI_Cal_Mode::GPU && (single || distributed))
    {
        const K_Vectors& mesh = *this->exx_ptr->p_kv;
        std::array<int, 2> real_density = {0, 0};
        if (matrices.size() == static_cast<size_t>(mesh.get_nks()) &&
            (nspin == 1 || (mesh.get_spin_mult() == 2 && mesh.is_uniform_mp())))
        {
            const int full = mesh.get_nkstot_nospin();
            if (mesh.get_nks() < nspin * full)
            {
                real_density = RI_2D_Comm::detail::time_reversal_density(
                    nspin, full, mesh.isk, mesh.kvec_d, mesh.wk, matrices);
            }
            else if (allow_projection && mesh.is_uniform_mp() && mesh.get_spin_mult() == nspin
                     && RI_2D_Comm::detail::full_invariant_mesh(nspin, full, mesh.isk, mesh.kvec_d, mesh.wk, matrices))
            {
                // 先逐块验证 D(R)，再由所有进程共同决定是否清理，验证期间不修改数据。
                bool valid = true;
                for (const auto& channel : density)
                {
                    for (const auto& row : channel)
                    {
                        for (const auto& entry : row.second)
                        {
                            const auto& block = entry.second;
                            valid = valid && RI_2D_Comm::detail::roundoff_real(block.read_ptr(), block.storage_size());
                        }
                    }
                }
                real_density = {valid, valid};
            }
        }
        if (!single)
        {
            RI::MPI_Wrapper::mpi_allreduce(real_density.data(), nspin, MPI_MIN, exchange.mpi_comm);
        }
        for (int spin = 0; spin < nspin; ++spin)
        {
            if (!real_density[spin])
            {
                continue;
            }
            // Paired terms are already real. Drop only the invariant-point
            // roundoff in the channel that passed on every rank.
            for (std::pair<const TA, std::map<TAC, RI::Tensor<Tdata>>>& row : density.at(spin))
            {
                for (std::pair<const TAC, RI::Tensor<Tdata>>& block : row.second)
                {
                    Tdata* values = block.second.ptr();
                    const size_t count = block.second.shape.get_shape_all();
                    for (size_t i = 0; i < count; ++i)
                    {
                        values[i] = std::real(values[i]);
                    }
                }
            }
        }
    }
#endif
    if (source_A == nullptr)
    {
        if (this->exx_ptr->get_info_ri().unfold_hybrid_images)
        {
            if (mix_density && this->exx_spacegroup_symmetry)
            {
                throw std::invalid_argument("Unfolded hybrid RI requires a full k mesh");
            }
            const std::array<int, 3> physical_period{{kv.nmp[0], kv.nmp[1], kv.nmp[2]}};
            const ModuleBase::Vector3<double>& k0 = this->exx_ptr->p_kv->kvec_d.at(0);
            const std::array<double, 3> mesh_origin{{k0.x, k0.y, k0.z}};
            const std::array<double, 3> input_phase{{0.0, 0.0, 0.0}};
            RI_2D_Comm::unfold_hybrid_images(density, physical_period,
                                            this->exx_ptr->hybrid_images_period(), mesh_origin, input_phase);
        }
    }
    else if (mix_density)
    {
        this->mix_common_density(density, ucell, *source_A, restart);
    }
    return density;
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::exx_before_all_runners(
    const K_Vectors& kv,
    const UnitCell& ucell,
    const Parallel_Blkcyclic& pv)
{
    ModuleBase::TITLE("Exx_LRI_Interface","exx_before_all_runners");
    this->refresh_symmetry(kv, ucell, pv);
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::refresh_symmetry(
    const K_Vectors& kv, const UnitCell& ucell, const Parallel_Blkcyclic& pv)
{
    ModuleBase::TITLE("Exx_LRI_Interface", "refresh_symmetry");
    this->symrot_.reset_symmetry();
    // initialize the rotation matrix in AO representation
    this->exx_spacegroup_symmetry = (ModuleSymmetry::Symmetry::symm_flag == 1);
    if (this->exx_spacegroup_symmetry)
    {
        const std::array<int, 3>& period = RI_Util::get_Born_vonKarmen_period(kv);
        this->symrot_.find_irred_sector(
            ucell.symm, ucell.atoms,
            ucell.nat, ucell.ntype, ucell.iat2it, ucell.iat2ia,
            RI_Util::get_Born_von_Karmen_cells(period), period, ucell.lat, PARAM.globalv.global_out_dir);
        this->symrot_.set_abfs_Lmax(this->exx_ptr->abfs_Lmax());
        this->symrot_.cal_Ms(kv, ucell.symm, ucell.atoms, ucell.latvec, ucell.lmax,
            ucell.nat, ucell.iat2it, ucell.iat2ia, pv, PARAM.inp.nspin);
    }
}

template <typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::exx_beforescf(
    const int istep,
    const K_Vectors &kv,
    const Charge_Mixing &chgmix,
    const UnitCell &ucell,
    const LCAO_Orbitals &orb,
    const Parallel_Blkcyclic &pv,
    const bool update_symmetry,
    const bool use_gpu)
{
    ModuleBase::TITLE("Exx_LRI_Interface","exx_beforescf");
#ifdef __MPI
    if (this->info_global.cal_exx)
    {
        if (this->exx_ptr->release_split_geometry())
        {
            this->flag_finish.ions = false;
            this->flag_finish.elec = false;
            this->flag_finish.force = false;
            this->flag_finish.stress = false;
        }
        if (update_symmetry)
        {
            this->refresh_symmetry(kv, ucell, pv);
        }

        if ((this->hexx_loaded_ && !this->restart_exx_)
            || (istep > 0)
            || (PARAM.inp.init_wfc == "file"))
        {
            XC_Functional::set_xc_type(ucell.atoms[0].ncpp.xc_func);
        }
        else
        {
            XC_Functional::set_xc_first_loop(ucell);
        }

        // Spencer's cutoff depends on the current cell volume. Rebuild the
        // convolved orbitals and their integral tables when its parameters
        // change: the tables depend on abfs_ccp, not just on the unchanged
        // atomic basis. Retain the basis and Gaunt table while invalidating
        // interpolation and point-value caches belonging to changed kernels.
        const auto coulomb_settings = RI_Util::update_coulomb_settings(
            this->exx_ptr->get_info_ri().coulomb_param, ucell, &kv);
        if (coulomb_settings != this->exx_ptr->coulomb_settings)
        {
            this->exx_ptr->refresh_coulomb(
                ucell,
                orb,
                coulomb_settings,
                use_gpu);
        }

        const Input_para& input = PARAM.inp;
        fixed_relax_ = input.calculation == "relax";
        this->cal_exx_ions(ucell, input.out_ri_cv);

        // 单次 SCF 后续只读 LibRI 的积分块。同步清除参数缓存，保证再次进入
        // exx_beforescf 时重建径向表。保留重启、后处理和多离子步的原有生命周期。
        if (input.calculation == "scf" && input.esolver_type == "ksdft" && input.device_exx == "gpu"
            && input.init_chg == "atomic" && !input.rpa && !input.out_ri_cv
            && RI::MPI_Wrapper::mpi_get_size(this->exx_ptr->mpi_comm) == 1)
        {
            this->exx_ptr->exx_objs.clear();
            this->exx_ptr->coulomb_settings.clear();
        }
    }

    // set initial parameter for mix_DMk_2D
    if(this->info_global.cal_exx)
    {
        if (this->exx_spacegroup_symmetry)
            { this->mix_DMk_2D.set_nks(kv.get_nkstot_nospin() * (PARAM.inp.nspin == 2 ? 2 : 1)); }
        else
            { this->mix_DMk_2D.set_nks(kv.get_nks()); }

        if (this->info_global.separate_loop)
        {
            this->mix_DMk_2D.set_mixing_plain(this->info_global.mixing_beta_for_loop1);
            this->mix_common_density_.set_mixing_plain(this->info_global.mixing_beta_for_loop1);
        }
        else
        {
            this->mix_DMk_2D.set_mixing(chgmix.get_mixing());
            this->mix_common_density_.set_mixing(chgmix.get_mixing());
        }

        // remember chgmix so exx_eachiterinit can re-borrow its mixing pointer after
        // mixing_restart's init_mixing() has reallocated it (else use-after-free -> SIGSEGV)
        this->p_chgmix_ = &chgmix;

        // for exx two_level scf
        this->two_level_step = 0;
    }
#endif // __MPI
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::exx_eachiterinit(const int istep,
                                                   const UnitCell& ucell,
                                                   const module_dm::DensityMatrix<T, double>& dm,
                                                   const K_Vectors& kv,
                                                   const Parallel_Orbitals& pv,
                                                   const int& iter,
                                                   const elecstate::ElecState& elec)
{
    ModuleBase::TITLE("Exx_LRI_Interface","exx_eachiterinit");
    if (this->info_global.cal_exx)
    {
        const auto& inp = PARAM.inp;
        if (!this->info_global.separate_loop
            && (this->two_level_step
                || istep > 0
                || inp.init_wfc == "file") // non separate loop case
            || (this->info_global.separate_loop
                && (istep > 0 || inp.init_wfc == "file")
                && this->two_level_step == 0
                && iter == 1)
           )  // refresh the initial hybrid Hamiltonian for the current geometry
        {
            bool flag_restart = (iter == 1) ? true : false;

            // the non-separate-loop DM mixer borrows chgmix's mixing object; mixing_restart may
            // have freed+reallocated it (Charge_Mixing::init_mixing), so re-borrow the live pointer.
            // if it changed, the borrowed engine's history was wiped -> the DM mixer must also
            // restart this iter (reset its per-k mixing_data), else fresh-engine + stale-history is
            // inconsistent and the 2nd SCF diverges.
            if (!this->info_global.separate_loop && this->p_chgmix_ != nullptr)
            {
                const void* cur_mixing = static_cast<const void*>(this->p_chgmix_->get_mixing());
                if (this->last_borrowed_mixing_ != nullptr && cur_mixing != this->last_borrowed_mixing_)
                    { flag_restart = true; }   
                this->last_borrowed_mixing_ = cur_mixing;
                this->mix_DMk_2D.set_mixing(this->p_chgmix_->get_mixing());
                this->mix_common_density_.set_mixing(this->p_chgmix_->get_mixing());
            }

            const elecstate::TDFieldManager* field = elec.pot->td_field_manager();
            const RI_2D_Comm::HybridDensityTime density_time = RI_2D_Comm::hybrid_density_time(istep, iter);
            const bool use_left_density = density_time == RI_2D_Comm::HybridDensityTime::Left;
            const auto& current = dm.get_dmk_vec();
            const bool resume = use_left_density && fixed_relax_;
            if (resume)
            {
                int valid = converged_step_ == istep - 1 && relaxed_dmk_.size() == current.size();
                for (size_t k = 0; valid && k < current.size(); ++k)
                {
                    valid = relaxed_dmk_[k].size() == current[k].size();
                }
                RI::MPI_Wrapper::mpi_allreduce(valid, MPI_MIN, this->exx_ptr->mpi_comm);
                if (!valid)
                {
                    ModuleBase::WARNING_QUIT("Exx_LRI_Interface", "Missing or incompatible previous relaxed DM(k)");
                }
            }
            const ModuleBase::Vector3<double>* source_A = nullptr;
            if (field != nullptr && field->gauge() == 2)
            {
                source_A = use_left_density ? &field->A_left_ha() : &field->A_right_ha();
            }
            const bool mix_density = true;
            const std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> Ds = this->prepare_exx_density(
                resume ? relaxed_dmk_ : current, ucell, kv, pv, inp.nspin, flag_restart, source_A, mix_density,
                allow_invariant_mesh_projection(inp));
            if (resume)
            {
                relaxed_dmk_.clear();
                converged_step_ = -1;
            }
            if (this->exx_spacegroup_symmetry && this->exx_ptr->info.exx_symmetry_realspace)
                { this->cal_exx_elec(Ds, ucell, pv, &this->symrot_); }
            else
                { this->cal_exx_elec(Ds, ucell, pv); }
        }
    }
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::exx_hamilt2rho(elecstate::ElecState& elec, const Parallel_Orbitals& pv, const  int iter)
{
    ModuleBase::TITLE("Exx_LRI_Interface","exx_hamilt2density");
    // Peize Lin add 2020.04.04
    if (XC_Functional::get_func_type() == 4 || XC_Functional::get_func_type() == 5)
    {
        // add exx
        // Peize Lin add 2016-12-03
        if (this->hexx_loaded_ && !this->restart_exx_
            && this->two_level_step == 0 && iter == 1)
        {
            // E_exx was read together with Hexx(R) from the CSR header. Convert it
            // back to the un-scaled value expected by Eexx (see set_exx below).
            this->exx_ptr->Eexx = this->eexx_loaded_ / this->info_global.hybrid_alpha;
        }
        bool cal_exx = this->info_global.cal_exx;
        double hybrid_alpha = this->info_global.hybrid_alpha;
        elec.set_exx(this->get_Eexx(), cal_exx, hybrid_alpha);
    }
    else
    {
        elec.f_en.exx = 0.;
    }
}

template<typename T, typename Tdata>
void Exx_LRI_Interface<T, Tdata>::exx_iter_finish(const K_Vectors& kv,
        const UnitCell& ucell,
        hamilt::Hamilt<T>& hamilt,
        elecstate::ElecState& elec,
        module_dm::DensityMatrix<T,double>* dm, // mohan add 2025-11-04
        const Parallel_Orbitals& pv,
        Charge_Mixing& chgmix,
        const double& scf_ene_thr,
        int& iter,
        const int istep,
        bool& conv_esolver)
{
    ModuleBase::TITLE("Exx_LRI_Interface","exx_iter_finish");

    // Legacy restart timing: write Hexx(R) at the first electronic iteration of
    // every outer EXX step (not only at the end of the SCF), so a restart
    // snapshot is available while the calculation is running.
    const bool separate_loop = this->info_global.separate_loop;
    const bool hexx_timing = (this->two_level_step > 0 || istep > 0) && (!separate_loop || iter == 1);
    const bool hexx_freq = (PARAM.inp.out_freq_ion <= 0) || (istep % PARAM.inp.out_freq_ion == 0);
    if (PARAM.inp.out_mat_exx[0] && this->info_global.cal_exx && hexx_timing && hexx_freq)
    {
        ModuleIO::write_Hexxs_csr(PARAM.globalv.global_out_dir, ucell, this->get_Hexxs(), elec.f_en.exx,
                                  PARAM.inp.out_mat_exx[1], istep, PARAM.inp.out_app_flag, pv);
    }

    if (this->info_global.cal_exx && conv_esolver)
    {
        // Kerker mixing does not work for the density matrix.
        // In the separate loop case, it can still work in the subsequent inner loops where Hexx(DM) is fixed.
        // In the non-separate loop case where Hexx(DM) is updated in every iteration of the 2nd loop, it should be
        // closed.
        if (!this->info_global.separate_loop)
        {
            chgmix.close_kerker_gg0();
        }
        const int two_level_step_before = this->two_level_step;
        conv_esolver = this->exx_after_converge(
            ucell,
            hamilt,
            *dm,
            kv,
            pv,
            PARAM.inp.nspin,
            iter,
            istep,
            elec.f_en.etot,
            scf_ene_thr, elec.pot->td_field_manager());

        if (conv_esolver && fixed_relax_)
        {
            relaxed_dmk_ = dm->get_dmk_vec();
            converged_step_ = istep;
        }

        // On the 0->1 transition, exx_after_converge switches the XC functional (PBE->hybrid), 
        // but v_eff was already set for this (converged) iteration under the OLD functional. 
        // Without this refresh, the 1st iteration of the EXX loop builds H from the stale GGA v_eff 
        // and then adds Hexx on top of it, double-counting exchange. 
        // Usually only that one iteration is affected and the loop washes it out; 
        // but when the 2nd loop converges immediately (density already exact, e.g. a minimal basis fixed by symmetry) 
        // the polluted H is the final one -- it gets diagonalized and written out by out_mat_hs.
        // cal_converged() is used rather than a bare update_from_charge() so that vnew (used
        // by force_scc) and descf stay consistent with the refreshed v_eff.
        if (!conv_esolver && two_level_step_before == 0 && this->two_level_step == 1)
        {
            elec.cal_converged();
        }
    }
    //else if ( PARAM.inp.rdmft && two_level_step ) { conv_esolver = true; }    // for RDMFT in the future to quit after the first iter of the exx-loop
}

template<typename T, typename Tdata>
bool Exx_LRI_Interface<T, Tdata>::exx_after_converge(
    const UnitCell& ucell,
    hamilt::Hamilt<T>& hamilt,
    const module_dm::DensityMatrix<T, double>& dm,
    const K_Vectors& kv,
    const Parallel_Orbitals& pv,
    const int& nspin,
    int& iter,
    const int& istep,
    const double& etot,
    const double& scf_ene_thr,
    const elecstate::TDFieldManager* field)
{   // only called if (this->info_global.cal_exx)
    ModuleBase::TITLE("Exx_LRI_Interface","exx_after_converge");
    auto restart_reset = [this]()
    { // avoid calling restart related procedure in the subsequent ion steps
        this->restart_exx_ = true;
        // Keep the energy paired with Hexxs until cal_exx_elec replaces both.
        // Clearing only Eexx makes the next ionic step use an exchange
        // Hamiltonian without its corresponding energy contribution.
    };

    // no separate_loop case
    if (!this->info_global.separate_loop)
    {
        this->hybrid_step_ = 1;

        // in no_separate_loop case, scf loop only did twice
        // in first scf loop, exx updated once in beginning,
        // in second scf loop, exx updated every iter

        if (this->two_level_step || istep > 0)
        {
            restart_reset();
            return true;
        }
        else
        {
            // update exx and redo scf
            XC_Functional::set_xc_type(ucell.atoms[0].ncpp.xc_func);
            iter = 0;
            std::cout << " Entering 2nd SCF, where EXX is updated" << std::endl;
            this->two_level_step++;
            return false;
        }
    }
    else
    { // has separate_loop case
        const double ediff = std::abs(etot - etot_last_outer_loop) * ModuleBase::Ry_to_eV;
        if (two_level_step)
            { std::cout << FmtCore::format(" deltaE (eV) from outer loop: %.8e \n", ediff); }
        // exx converged or get max exx steps
        if (this->two_level_step == this->hybrid_step_
            || (iter == 1 && this->two_level_step != 0) // density convergence of outer loop
            || (ediff < scf_ene_thr && this->two_level_step != 0))   //energy convergence of outer loop
        {
            restart_reset();
            return true;
        }
        else
        {
            this->etot_last_outer_loop = etot;
            // update exx and redo scf
            if (this->two_level_step == 0)
                { XC_Functional::set_xc_type(ucell.atoms[0].ncpp.xc_func); }

            std::cout << " Updating EXX " << std::flush;
            timeval t_start;       gettimeofday(&t_start, nullptr);

            // if init_wfc == "file", DM is calculated in the 1st iter of the 1st two-level step, so we mix it here
            const auto& inp = PARAM.inp;
            const bool flag_restart = (this->two_level_step == 0 && inp.init_wfc != "file") ? true : false;

            const ModuleBase::Vector3<double>* source_A = nullptr;
            if (field != nullptr && field->gauge() == 2)
            {
                source_A = &field->A_right_ha();
            }
            const bool mix_density = true;
            const std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>> Ds =
                this->prepare_exx_density(dm.get_dmk_vec(), ucell, kv, pv, nspin, flag_restart, source_A, mix_density,
                                          allow_invariant_mesh_projection(inp));
            if(this->exx_spacegroup_symmetry && this->exx_ptr->info.exx_symmetry_realspace)
                { this->cal_exx_elec(Ds, ucell, pv, &this->symrot_); }
            else
                { this->cal_exx_elec(Ds, ucell, pv); }    // restore DM but not Hexx

            iter = 0;
            this->two_level_step++;

            timeval t_end;       gettimeofday(&t_end, nullptr);
            std::cout << "and rerun SCF\t"
                << std::setprecision(3) << std::scientific
                << (double)(t_end.tv_sec-t_start.tv_sec) + (double)(t_end.tv_usec-t_start.tv_usec)/1000000.0
                << std::defaultfloat << " (s)" << std::endl;
            return false;
        }
    }   // if(this->info_global.separate_loop)
    restart_reset();
    return true;
}

template class Exx_LRI_Interface<double, double>;
template class Exx_LRI_Interface<double, std::complex<double>>;
template class Exx_LRI_Interface<std::complex<double>, double>;
template class Exx_LRI_Interface<std::complex<double>, std::complex<double>>;
