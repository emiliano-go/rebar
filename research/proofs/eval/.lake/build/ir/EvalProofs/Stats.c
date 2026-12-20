// Lean compiler output
// Module: EvalProofs.Stats
// Imports: public import Init public meta import Init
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
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_add(lean_object*, lean_object*);
lean_object* lean_nat_pow(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_eval__proofs_EvalProofs_majority(uint8_t, uint8_t, uint8_t);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_majority___boxed(lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__0 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__0_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__0_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__1 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__1_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__2 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__2_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__2_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__3 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__3_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__4 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__4_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__4_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__5 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__5_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__6 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__6_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__6_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__7 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__7_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__0_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__8 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__8_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__2_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__9 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__9_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__4_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__10 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__10_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__6_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__11 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__11_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__11_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__12 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__12_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__10_value),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__12_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__13 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__13_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__9_value),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__13_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__14 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__14_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__8_value),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__14_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__15 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__15_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__7_value),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__15_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__16 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__16_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__5_value),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__16_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__17 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__17_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__3_value),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__17_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__18 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__18_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_patterns___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__1_value),((lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__18_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_patterns___closed__19 = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__19_value;
LEAN_EXPORT const lean_object* lp_eval__proofs_EvalProofs_patterns = (const lean_object*)&lp_eval__proofs_EvalProofs_patterns___closed__19_value;
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_errCount(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_errCount___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_errWeight(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_errWeight___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_binomial(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_binomial___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_eval__proofs_EvalProofs_majority(uint8_t v_a_1_, uint8_t v_b_2_, uint8_t v_c_3_){
_start:
{
if (v_a_1_ == 0)
{
goto v___jp_4_;
}
else
{
if (v_b_2_ == 0)
{
goto v___jp_4_;
}
else
{
return v_b_2_;
}
}
v___jp_4_:
{
if (v_a_1_ == 0)
{
if (v_b_2_ == 0)
{
return v_b_2_;
}
else
{
return v_c_3_;
}
}
else
{
if (v_c_3_ == 0)
{
if (v_b_2_ == 0)
{
return v_b_2_;
}
else
{
return v_c_3_;
}
}
else
{
return v_c_3_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_majority___boxed(lean_object* v_a_5_, lean_object* v_b_6_, lean_object* v_c_7_){
_start:
{
uint8_t v_a_boxed_8_; uint8_t v_b_boxed_9_; uint8_t v_c_boxed_10_; uint8_t v_res_11_; lean_object* v_r_12_; 
v_a_boxed_8_ = lean_unbox(v_a_5_);
v_b_boxed_9_ = lean_unbox(v_b_6_);
v_c_boxed_10_ = lean_unbox(v_c_7_);
v_res_11_ = lp_eval__proofs_EvalProofs_majority(v_a_boxed_8_, v_b_boxed_9_, v_c_boxed_10_);
v_r_12_ = lean_box(v_res_11_);
return v_r_12_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_errCount(lean_object* v_p_88_){
_start:
{
lean_object* v_snd_90_; lean_object* v___y_91_; lean_object* v___y_92_; lean_object* v_fst_97_; lean_object* v_snd_98_; lean_object* v___y_100_; uint8_t v___x_107_; 
v_fst_97_ = lean_ctor_get(v_p_88_, 0);
v_snd_98_ = lean_ctor_get(v_p_88_, 1);
v___x_107_ = lean_unbox(v_fst_97_);
if (v___x_107_ == 0)
{
lean_object* v___x_108_; 
v___x_108_ = lean_unsigned_to_nat(0u);
v___y_100_ = v___x_108_;
goto v___jp_99_;
}
else
{
lean_object* v___x_109_; 
v___x_109_ = lean_unsigned_to_nat(1u);
v___y_100_ = v___x_109_;
goto v___jp_99_;
}
v___jp_89_:
{
lean_object* v___x_93_; uint8_t v___x_94_; 
v___x_93_ = lean_nat_add(v___y_91_, v___y_92_);
v___x_94_ = lean_unbox(v_snd_90_);
if (v___x_94_ == 0)
{
return v___x_93_;
}
else
{
lean_object* v___x_95_; lean_object* v___x_96_; 
v___x_95_ = lean_unsigned_to_nat(1u);
v___x_96_ = lean_nat_add(v___x_93_, v___x_95_);
lean_dec(v___x_93_);
return v___x_96_;
}
}
v___jp_99_:
{
lean_object* v_fst_101_; uint8_t v___x_102_; 
v_fst_101_ = lean_ctor_get(v_snd_98_, 0);
v___x_102_ = lean_unbox(v_fst_101_);
if (v___x_102_ == 0)
{
lean_object* v_snd_103_; lean_object* v___x_104_; 
v_snd_103_ = lean_ctor_get(v_snd_98_, 1);
v___x_104_ = lean_unsigned_to_nat(0u);
v_snd_90_ = v_snd_103_;
v___y_91_ = v___y_100_;
v___y_92_ = v___x_104_;
goto v___jp_89_;
}
else
{
lean_object* v_snd_105_; lean_object* v___x_106_; 
v_snd_105_ = lean_ctor_get(v_snd_98_, 1);
v___x_106_ = lean_unsigned_to_nat(1u);
v_snd_90_ = v_snd_105_;
v___y_91_ = v___y_100_;
v___y_92_ = v___x_106_;
goto v___jp_89_;
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_errCount___boxed(lean_object* v_p_110_){
_start:
{
lean_object* v_res_111_; 
v_res_111_ = lp_eval__proofs_EvalProofs_errCount(v_p_110_);
lean_dec_ref(v_p_110_);
return v_res_111_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_errWeight(lean_object* v_p_112_){
_start:
{
lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; 
v___x_113_ = lean_unsigned_to_nat(3u);
v___x_114_ = lp_eval__proofs_EvalProofs_errCount(v_p_112_);
v___x_115_ = lean_nat_sub(v___x_113_, v___x_114_);
lean_dec(v___x_114_);
v___x_116_ = lean_nat_pow(v___x_113_, v___x_115_);
lean_dec(v___x_115_);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_errWeight___boxed(lean_object* v_p_117_){
_start:
{
lean_object* v_res_118_; 
v_res_118_ = lp_eval__proofs_EvalProofs_errWeight(v_p_117_);
lean_dec_ref(v_p_117_);
return v_res_118_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_binomial(lean_object* v_x_119_, lean_object* v_x_120_){
_start:
{
lean_object* v_zero_121_; uint8_t v_isZero_122_; 
v_zero_121_ = lean_unsigned_to_nat(0u);
v_isZero_122_ = lean_nat_dec_eq(v_x_120_, v_zero_121_);
if (v_isZero_122_ == 1)
{
lean_object* v___x_123_; 
v___x_123_ = lean_unsigned_to_nat(1u);
return v___x_123_;
}
else
{
uint8_t v_isZero_124_; 
v_isZero_124_ = lean_nat_dec_eq(v_x_119_, v_zero_121_);
if (v_isZero_124_ == 1)
{
return v_zero_121_;
}
else
{
lean_object* v_one_125_; lean_object* v_n_126_; lean_object* v_n_127_; lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; 
v_one_125_ = lean_unsigned_to_nat(1u);
v_n_126_ = lean_nat_sub(v_x_120_, v_one_125_);
v_n_127_ = lean_nat_sub(v_x_119_, v_one_125_);
v___x_128_ = lp_eval__proofs_EvalProofs_binomial(v_n_127_, v_n_126_);
v___x_129_ = lean_nat_add(v_n_126_, v_one_125_);
lean_dec(v_n_126_);
v___x_130_ = lp_eval__proofs_EvalProofs_binomial(v_n_127_, v___x_129_);
lean_dec(v___x_129_);
lean_dec(v_n_127_);
v___x_131_ = lean_nat_add(v___x_128_, v___x_130_);
lean_dec(v___x_130_);
lean_dec(v___x_128_);
return v___x_131_;
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_binomial___boxed(lean_object* v_x_132_, lean_object* v_x_133_){
_start:
{
lean_object* v_res_134_; 
v_res_134_ = lp_eval__proofs_EvalProofs_binomial(v_x_132_, v_x_133_);
lean_dec(v_x_133_);
lean_dec(v_x_132_);
return v_res_134_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_eval__proofs_EvalProofs_Stats(uint8_t builtin) {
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
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
