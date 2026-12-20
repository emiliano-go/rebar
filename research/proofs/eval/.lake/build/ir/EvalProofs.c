// Lean compiler output
// Module: EvalProofs
// Imports: public import Init public meta import Init public import EvalProofs.Cascade public import EvalProofs.Equivalence public import EvalProofs.Contamination public import EvalProofs.Stats
#include <lean/lean.h>
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-label"
#elif defined(__GNUC__) && !defined(__CLANG__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#ifdef __cplusplus
extern "C" {
#endif
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_eval__proofs_EvalProofs_Cascade(uint8_t builtin);
lean_object* initialize_eval__proofs_EvalProofs_Equivalence(uint8_t builtin);
lean_object* initialize_eval__proofs_EvalProofs_Contamination(uint8_t builtin);
lean_object* initialize_eval__proofs_EvalProofs_Stats(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_eval__proofs_EvalProofs(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
lean_initialize_runtime_module();
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_eval__proofs_EvalProofs_Cascade(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_eval__proofs_EvalProofs_Equivalence(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_eval__proofs_EvalProofs_Contamination(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_eval__proofs_EvalProofs_Stats(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
