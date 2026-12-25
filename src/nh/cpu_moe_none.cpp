// cpu_moe_none.cpp - CpuMoe where the build has no core products (machine.h kHasCorePool false: the N1X, whose GPU
// holds every expert). The model refuses to load before it would create one (model.cpp), so none of this runs; it is
// here so that the callers need no #ifdef.
#include "src/nh/cpu_moe.h"

namespace fp4::nh {

struct CpuMoe::Impl {};

CpuMoe::CpuMoe(const CpuExperts*, MoeJob*, MoeDone*, CpuMoeOptions, const MoeHint*) {}
CpuMoe::~CpuMoe() = default;
void CpuMoe::stop() {}
void CpuMoe::wake() {}
double CpuMoe::busy_seconds() const { return 0; }
std::string CpuMoe::report() const { return {}; }
void CpuMoe::serve(const MoeJob&, MoeDone&) {}
void CpuMoe::post(const RowsJob*) {}
std::string CpuMoe::rows_report() const { return {}; }

}  // namespace fp4::nh
