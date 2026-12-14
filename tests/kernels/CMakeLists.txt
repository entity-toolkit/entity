# cmake-lint: disable=C0103,C0111
# ------------------------------
# @brief: Generates tests for the `ntt_kernels` module
#
# @uses:
#
# * kokkos [required]
# * plog [required]
# * mpi [optional]
# ------------------------------

set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../)

function(gen_test title)
  set(exec test-kernels-${title}.xc)
  set(src ${title}.cpp)
  add_executable(${exec} ${src})

  set(libs ntt_kernels ntt_metrics ntt_framework)
  add_dependencies(${exec} ${libs})
  target_link_libraries(${exec} PRIVATE ${libs})

  add_test(NAME "KERNELS::${title}" COMMAND "${exec}")
endfunction()

gen_test(faraday_mink)
gen_test(ampere_mink)
gen_test(deposit)
gen_test(deposit_pole)
if(${tiled_deposit})
  gen_test(deposit_tiled)
endif()
gen_test(digital_filter)
gen_test(particle_moments)
# TEMPORARY: old vs new moment deposition; remove with kernels/particle_moments.hpp
gen_test(moments_old_vs_new)
gen_test(fields_to_phys)
gen_test(prtls_to_phys)
gen_test(gca_pusher)
gen_test(prtl_bc)
gen_test(flds_bc)
gen_test(pusher)
gen_test(ext_force)
gen_test(reduced_stats)
gen_test(reduced_particle_stats)
gen_test(custom_emission)
gen_test(custom_prtl_update)
