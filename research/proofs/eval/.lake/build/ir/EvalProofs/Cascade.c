// Lean compiler output
// Module: EvalProofs.Cascade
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
lean_object* lean_nat_to_int(lean_object*);
lean_object* l_Bool_repr___redArg(uint8_t);
lean_object* lean_string_length(lean_object*);
uint8_t lean_int_dec_lt(lean_object*, lean_object*);
lean_object* l_Int_repr(lean_object*);
lean_object* l_Repr_addAppParen(lean_object*, lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
lean_object* lean_array_mk(lean_object*);
lean_object* lean_array_get_size(lean_object*);
uint8_t lean_nat_dec_lt(lean_object*, lean_object*);
size_t lean_usize_of_nat(lean_object*);
uint8_t lean_usize_dec_eq(size_t, size_t);
size_t lean_usize_sub(size_t, size_t);
lean_object* lean_array_uget_borrowed(lean_object*, size_t);
lean_object* lean_int_add(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* lean_nat_shiftr(lean_object*, lean_object*);
lean_object* l_List_lengthTR___redArg(lean_object*);
static const lean_string_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "{ "};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__0 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__0_value;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "g"};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__1 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__1_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__1_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__2 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__2_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__2_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__3 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__3_value;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = " := "};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__4 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__4_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__4_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__5 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__5_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__3_value),((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__5_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__6 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__6_value;
static lean_once_cell_t lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__7;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "bad"};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__8 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__8_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__8_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__9 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__9_value;
static lean_once_cell_t lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__10;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = " }"};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__11 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__11_value;
static lean_once_cell_t lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__12;
static lean_once_cell_t lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__13;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__0_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__14 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__14_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__11_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__15 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__15_value;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ","};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__16 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__16_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__16_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__17 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__17_value;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "l"};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__18 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__18_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__18_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__19 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__19_value;
static lean_once_cell_t lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20;
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_eval__proofs_EvalProofs_instReprObs___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_eval__proofs_EvalProofs_instReprObs_repr___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_eval__proofs_EvalProofs_instReprObs___closed__0 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs___closed__0_value;
LEAN_EXPORT const lean_object* lp_eval__proofs_EvalProofs_instReprObs = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprObs___closed__0_value;
LEAN_EXPORT lean_object* lp_eval__proofs___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1_spec__2(lean_object*, size_t, size_t, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1_spec__2___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_List_sumTR___at___00EvalProofs_gains_spec__1(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_List_mapTR_loop___at___00EvalProofs_gains_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_gains(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_List_mapTR_loop___at___00EvalProofs_lowers_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_lowers(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_List_filterTR_loop___at___00EvalProofs_badCount_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_badCount(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_halves(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_halves___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__7(void){
_start:
{
lean_object* v___x_14_; lean_object* v___x_15_; 
v___x_14_ = lean_unsigned_to_nat(5u);
v___x_15_ = lean_nat_to_int(v___x_14_);
return v___x_15_;
}
}
static lean_object* _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__10(void){
_start:
{
lean_object* v___x_19_; lean_object* v___x_20_; 
v___x_19_ = lean_unsigned_to_nat(7u);
v___x_20_ = lean_nat_to_int(v___x_19_);
return v___x_20_;
}
}
static lean_object* _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__12(void){
_start:
{
lean_object* v___x_22_; lean_object* v___x_23_; 
v___x_22_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__0));
v___x_23_ = lean_string_length(v___x_22_);
return v___x_23_;
}
}
static lean_object* _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__13(void){
_start:
{
lean_object* v___x_24_; lean_object* v___x_25_; 
v___x_24_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__12, &lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__12_once, _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__12);
v___x_25_ = lean_nat_to_int(v___x_24_);
return v___x_25_;
}
}
static lean_object* _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20(void){
_start:
{
lean_object* v___x_36_; lean_object* v___x_37_; 
v___x_36_ = lean_unsigned_to_nat(0u);
v___x_37_ = lean_nat_to_int(v___x_36_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg(lean_object* v_x_38_){
_start:
{
lean_object* v_g_39_; lean_object* v_l_40_; uint8_t v_bad_41_; lean_object* v___x_42_; lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___y_46_; lean_object* v___y_47_; lean_object* v___y_48_; uint8_t v___y_49_; lean_object* v___y_50_; lean_object* v___y_72_; lean_object* v___x_92_; lean_object* v___x_93_; uint8_t v___x_94_; 
v_g_39_ = lean_ctor_get(v_x_38_, 0);
v_l_40_ = lean_ctor_get(v_x_38_, 1);
v_bad_41_ = lean_ctor_get_uint8(v_x_38_, sizeof(void*)*2);
v___x_42_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__5));
v___x_43_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__6));
v___x_44_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__7, &lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__7_once, _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__7);
v___x_92_ = lean_unsigned_to_nat(0u);
v___x_93_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20, &lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20_once, _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20);
v___x_94_ = lean_int_dec_lt(v_g_39_, v___x_93_);
if (v___x_94_ == 0)
{
lean_object* v___x_95_; lean_object* v___x_96_; 
v___x_95_ = l_Int_repr(v_g_39_);
v___x_96_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_96_, 0, v___x_95_);
v___y_72_ = v___x_96_;
goto v___jp_71_;
}
else
{
lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; 
v___x_97_ = l_Int_repr(v_g_39_);
v___x_98_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_98_, 0, v___x_97_);
v___x_99_ = l_Repr_addAppParen(v___x_98_, v___x_92_);
v___y_72_ = v___x_99_;
goto v___jp_71_;
}
v___jp_45_:
{
lean_object* v___x_51_; lean_object* v___x_52_; lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; 
v___x_51_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_51_, 0, v___x_44_);
lean_ctor_set(v___x_51_, 1, v___y_50_);
v___x_52_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_52_, 0, v___x_51_);
lean_ctor_set_uint8(v___x_52_, sizeof(void*)*1, v___y_49_);
v___x_53_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_53_, 0, v___y_47_);
lean_ctor_set(v___x_53_, 1, v___x_52_);
lean_inc(v___y_46_);
v___x_54_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_54_, 0, v___x_53_);
lean_ctor_set(v___x_54_, 1, v___y_46_);
lean_inc(v___y_48_);
v___x_55_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_55_, 0, v___x_54_);
lean_ctor_set(v___x_55_, 1, v___y_48_);
v___x_56_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__9));
v___x_57_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_57_, 0, v___x_55_);
lean_ctor_set(v___x_57_, 1, v___x_56_);
v___x_58_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_58_, 0, v___x_57_);
lean_ctor_set(v___x_58_, 1, v___x_42_);
v___x_59_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__10, &lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__10_once, _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__10);
v___x_60_ = l_Bool_repr___redArg(v_bad_41_);
v___x_61_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_61_, 0, v___x_59_);
lean_ctor_set(v___x_61_, 1, v___x_60_);
v___x_62_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_62_, 0, v___x_61_);
lean_ctor_set_uint8(v___x_62_, sizeof(void*)*1, v___y_49_);
v___x_63_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_63_, 0, v___x_58_);
lean_ctor_set(v___x_63_, 1, v___x_62_);
v___x_64_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__13, &lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__13_once, _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__13);
v___x_65_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__14));
v___x_66_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_66_, 0, v___x_65_);
lean_ctor_set(v___x_66_, 1, v___x_63_);
v___x_67_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__15));
v___x_68_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_68_, 0, v___x_66_);
lean_ctor_set(v___x_68_, 1, v___x_67_);
v___x_69_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_69_, 0, v___x_64_);
lean_ctor_set(v___x_69_, 1, v___x_68_);
v___x_70_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_70_, 0, v___x_69_);
lean_ctor_set_uint8(v___x_70_, sizeof(void*)*1, v___y_49_);
return v___x_70_;
}
v___jp_71_:
{
lean_object* v___x_73_; uint8_t v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; lean_object* v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; uint8_t v___x_86_; 
v___x_73_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_73_, 0, v___x_44_);
lean_ctor_set(v___x_73_, 1, v___y_72_);
v___x_74_ = 0;
v___x_75_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_75_, 0, v___x_73_);
lean_ctor_set_uint8(v___x_75_, sizeof(void*)*1, v___x_74_);
v___x_76_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_76_, 0, v___x_43_);
lean_ctor_set(v___x_76_, 1, v___x_75_);
v___x_77_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__17));
v___x_78_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_78_, 0, v___x_76_);
lean_ctor_set(v___x_78_, 1, v___x_77_);
v___x_79_ = lean_box(1);
v___x_80_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_80_, 0, v___x_78_);
lean_ctor_set(v___x_80_, 1, v___x_79_);
v___x_81_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__19));
v___x_82_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_82_, 0, v___x_80_);
lean_ctor_set(v___x_82_, 1, v___x_81_);
v___x_83_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_83_, 0, v___x_82_);
lean_ctor_set(v___x_83_, 1, v___x_42_);
v___x_84_ = lean_unsigned_to_nat(0u);
v___x_85_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20, &lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20_once, _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20);
v___x_86_ = lean_int_dec_lt(v_l_40_, v___x_85_);
if (v___x_86_ == 0)
{
lean_object* v___x_87_; lean_object* v___x_88_; 
v___x_87_ = l_Int_repr(v_l_40_);
v___x_88_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_88_, 0, v___x_87_);
v___y_46_ = v___x_77_;
v___y_47_ = v___x_83_;
v___y_48_ = v___x_79_;
v___y_49_ = v___x_74_;
v___y_50_ = v___x_88_;
goto v___jp_45_;
}
else
{
lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; 
v___x_89_ = l_Int_repr(v_l_40_);
v___x_90_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v___x_90_, 0, v___x_89_);
v___x_91_ = l_Repr_addAppParen(v___x_90_, v___x_84_);
v___y_46_ = v___x_77_;
v___y_47_ = v___x_83_;
v___y_48_ = v___x_79_;
v___y_49_ = v___x_74_;
v___y_50_ = v___x_91_;
goto v___jp_45_;
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___boxed(lean_object* v_x_100_){
_start:
{
lean_object* v_res_101_; 
v_res_101_ = lp_eval__proofs_EvalProofs_instReprObs_repr___redArg(v_x_100_);
lean_dec_ref(v_x_100_);
return v_res_101_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr(lean_object* v_x_102_, lean_object* v_prec_103_){
_start:
{
lean_object* v___x_104_; 
v___x_104_ = lp_eval__proofs_EvalProofs_instReprObs_repr___redArg(v_x_102_);
return v___x_104_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprObs_repr___boxed(lean_object* v_x_105_, lean_object* v_prec_106_){
_start:
{
lean_object* v_res_107_; 
v_res_107_ = lp_eval__proofs_EvalProofs_instReprObs_repr(v_x_105_, v_prec_106_);
lean_dec(v_prec_106_);
lean_dec_ref(v_x_105_);
return v_res_107_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1_spec__2(lean_object* v_as_110_, size_t v_i_111_, size_t v_stop_112_, lean_object* v_b_113_){
_start:
{
uint8_t v___x_114_; 
v___x_114_ = lean_usize_dec_eq(v_i_111_, v_stop_112_);
if (v___x_114_ == 0)
{
size_t v___x_115_; size_t v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_115_ = ((size_t)1ULL);
v___x_116_ = lean_usize_sub(v_i_111_, v___x_115_);
v___x_117_ = lean_array_uget_borrowed(v_as_110_, v___x_116_);
v___x_118_ = lean_int_add(v___x_117_, v_b_113_);
lean_dec(v_b_113_);
v_i_111_ = v___x_116_;
v_b_113_ = v___x_118_;
goto _start;
}
else
{
return v_b_113_;
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1_spec__2___boxed(lean_object* v_as_120_, lean_object* v_i_121_, lean_object* v_stop_122_, lean_object* v_b_123_){
_start:
{
size_t v_i_boxed_124_; size_t v_stop_boxed_125_; lean_object* v_res_126_; 
v_i_boxed_124_ = lean_unbox_usize(v_i_121_);
lean_dec(v_i_121_);
v_stop_boxed_125_ = lean_unbox_usize(v_stop_122_);
lean_dec(v_stop_122_);
v_res_126_ = lp_eval__proofs___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1_spec__2(v_as_120_, v_i_boxed_124_, v_stop_boxed_125_, v_b_123_);
lean_dec_ref(v_as_120_);
return v_res_126_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1(lean_object* v_init_127_, lean_object* v_l_128_){
_start:
{
lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; uint8_t v___x_132_; 
v___x_129_ = lean_array_mk(v_l_128_);
v___x_130_ = lean_array_get_size(v___x_129_);
v___x_131_ = lean_unsigned_to_nat(0u);
v___x_132_ = lean_nat_dec_lt(v___x_131_, v___x_130_);
if (v___x_132_ == 0)
{
lean_dec_ref(v___x_129_);
return v_init_127_;
}
else
{
size_t v___x_133_; size_t v___x_134_; lean_object* v___x_135_; 
v___x_133_ = lean_usize_of_nat(v___x_130_);
v___x_134_ = ((size_t)0ULL);
v___x_135_ = lp_eval__proofs___private_Init_Data_Array_Basic_0__Array_foldrMUnsafe_fold___at___00List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1_spec__2(v___x_129_, v___x_133_, v___x_134_, v_init_127_);
lean_dec_ref(v___x_129_);
return v___x_135_;
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_List_sumTR___at___00EvalProofs_gains_spec__1(lean_object* v_l_136_){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; 
v___x_137_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20, &lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20_once, _init_lp_eval__proofs_EvalProofs_instReprObs_repr___redArg___closed__20);
v___x_138_ = lp_eval__proofs_List_foldrTR___at___00List_sumTR___at___00EvalProofs_gains_spec__1_spec__1(v___x_137_, v_l_136_);
return v___x_138_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_List_mapTR_loop___at___00EvalProofs_gains_spec__0(lean_object* v_a_139_, lean_object* v_a_140_){
_start:
{
if (lean_obj_tag(v_a_139_) == 0)
{
lean_object* v___x_141_; 
v___x_141_ = l_List_reverse___redArg(v_a_140_);
return v___x_141_;
}
else
{
lean_object* v_head_142_; lean_object* v_tail_143_; lean_object* v___x_145_; uint8_t v_isShared_146_; uint8_t v_isSharedCheck_152_; 
v_head_142_ = lean_ctor_get(v_a_139_, 0);
v_tail_143_ = lean_ctor_get(v_a_139_, 1);
v_isSharedCheck_152_ = !lean_is_exclusive(v_a_139_);
if (v_isSharedCheck_152_ == 0)
{
v___x_145_ = v_a_139_;
v_isShared_146_ = v_isSharedCheck_152_;
goto v_resetjp_144_;
}
else
{
lean_inc(v_tail_143_);
lean_inc(v_head_142_);
lean_dec(v_a_139_);
v___x_145_ = lean_box(0);
v_isShared_146_ = v_isSharedCheck_152_;
goto v_resetjp_144_;
}
v_resetjp_144_:
{
lean_object* v_g_147_; lean_object* v___x_149_; 
v_g_147_ = lean_ctor_get(v_head_142_, 0);
lean_inc(v_g_147_);
lean_dec(v_head_142_);
if (v_isShared_146_ == 0)
{
lean_ctor_set(v___x_145_, 1, v_a_140_);
lean_ctor_set(v___x_145_, 0, v_g_147_);
v___x_149_ = v___x_145_;
goto v_reusejp_148_;
}
else
{
lean_object* v_reuseFailAlloc_151_; 
v_reuseFailAlloc_151_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_151_, 0, v_g_147_);
lean_ctor_set(v_reuseFailAlloc_151_, 1, v_a_140_);
v___x_149_ = v_reuseFailAlloc_151_;
goto v_reusejp_148_;
}
v_reusejp_148_:
{
v_a_139_ = v_tail_143_;
v_a_140_ = v___x_149_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_gains(lean_object* v_xs_153_){
_start:
{
lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; 
v___x_154_ = lean_box(0);
v___x_155_ = lp_eval__proofs_List_mapTR_loop___at___00EvalProofs_gains_spec__0(v_xs_153_, v___x_154_);
v___x_156_ = lp_eval__proofs_List_sumTR___at___00EvalProofs_gains_spec__1(v___x_155_);
return v___x_156_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_List_mapTR_loop___at___00EvalProofs_lowers_spec__0(lean_object* v_a_157_, lean_object* v_a_158_){
_start:
{
if (lean_obj_tag(v_a_157_) == 0)
{
lean_object* v___x_159_; 
v___x_159_ = l_List_reverse___redArg(v_a_158_);
return v___x_159_;
}
else
{
lean_object* v_head_160_; lean_object* v_tail_161_; lean_object* v___x_163_; uint8_t v_isShared_164_; uint8_t v_isSharedCheck_170_; 
v_head_160_ = lean_ctor_get(v_a_157_, 0);
v_tail_161_ = lean_ctor_get(v_a_157_, 1);
v_isSharedCheck_170_ = !lean_is_exclusive(v_a_157_);
if (v_isSharedCheck_170_ == 0)
{
v___x_163_ = v_a_157_;
v_isShared_164_ = v_isSharedCheck_170_;
goto v_resetjp_162_;
}
else
{
lean_inc(v_tail_161_);
lean_inc(v_head_160_);
lean_dec(v_a_157_);
v___x_163_ = lean_box(0);
v_isShared_164_ = v_isSharedCheck_170_;
goto v_resetjp_162_;
}
v_resetjp_162_:
{
lean_object* v_l_165_; lean_object* v___x_167_; 
v_l_165_ = lean_ctor_get(v_head_160_, 1);
lean_inc(v_l_165_);
lean_dec(v_head_160_);
if (v_isShared_164_ == 0)
{
lean_ctor_set(v___x_163_, 1, v_a_158_);
lean_ctor_set(v___x_163_, 0, v_l_165_);
v___x_167_ = v___x_163_;
goto v_reusejp_166_;
}
else
{
lean_object* v_reuseFailAlloc_169_; 
v_reuseFailAlloc_169_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_169_, 0, v_l_165_);
lean_ctor_set(v_reuseFailAlloc_169_, 1, v_a_158_);
v___x_167_ = v_reuseFailAlloc_169_;
goto v_reusejp_166_;
}
v_reusejp_166_:
{
v_a_157_ = v_tail_161_;
v_a_158_ = v___x_167_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_lowers(lean_object* v_xs_171_){
_start:
{
lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_172_ = lean_box(0);
v___x_173_ = lp_eval__proofs_List_mapTR_loop___at___00EvalProofs_lowers_spec__0(v_xs_171_, v___x_172_);
v___x_174_ = lp_eval__proofs_List_sumTR___at___00EvalProofs_gains_spec__1(v___x_173_);
return v___x_174_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_List_filterTR_loop___at___00EvalProofs_badCount_spec__0(lean_object* v_a_175_, lean_object* v_a_176_){
_start:
{
if (lean_obj_tag(v_a_175_) == 0)
{
lean_object* v___x_177_; 
v___x_177_ = l_List_reverse___redArg(v_a_176_);
return v___x_177_;
}
else
{
lean_object* v_head_178_; uint8_t v_bad_179_; 
v_head_178_ = lean_ctor_get(v_a_175_, 0);
v_bad_179_ = lean_ctor_get_uint8(v_head_178_, sizeof(void*)*2);
if (v_bad_179_ == 0)
{
lean_object* v_tail_180_; 
v_tail_180_ = lean_ctor_get(v_a_175_, 1);
lean_inc(v_tail_180_);
lean_dec_ref_known(v_a_175_, 2);
v_a_175_ = v_tail_180_;
goto _start;
}
else
{
lean_object* v_tail_182_; lean_object* v___x_184_; uint8_t v_isShared_185_; uint8_t v_isSharedCheck_190_; 
lean_inc(v_head_178_);
v_tail_182_ = lean_ctor_get(v_a_175_, 1);
v_isSharedCheck_190_ = !lean_is_exclusive(v_a_175_);
if (v_isSharedCheck_190_ == 0)
{
lean_object* v_unused_191_; 
v_unused_191_ = lean_ctor_get(v_a_175_, 0);
lean_dec(v_unused_191_);
v___x_184_ = v_a_175_;
v_isShared_185_ = v_isSharedCheck_190_;
goto v_resetjp_183_;
}
else
{
lean_inc(v_tail_182_);
lean_dec(v_a_175_);
v___x_184_ = lean_box(0);
v_isShared_185_ = v_isSharedCheck_190_;
goto v_resetjp_183_;
}
v_resetjp_183_:
{
lean_object* v___x_187_; 
if (v_isShared_185_ == 0)
{
lean_ctor_set(v___x_184_, 1, v_a_176_);
v___x_187_ = v___x_184_;
goto v_reusejp_186_;
}
else
{
lean_object* v_reuseFailAlloc_189_; 
v_reuseFailAlloc_189_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_189_, 0, v_head_178_);
lean_ctor_set(v_reuseFailAlloc_189_, 1, v_a_176_);
v___x_187_ = v_reuseFailAlloc_189_;
goto v_reusejp_186_;
}
v_reusejp_186_:
{
v_a_175_ = v_tail_182_;
v_a_176_ = v___x_187_;
goto _start;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_badCount(lean_object* v_xs_192_){
_start:
{
lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; 
v___x_193_ = lean_box(0);
v___x_194_ = lp_eval__proofs_List_filterTR_loop___at___00EvalProofs_badCount_spec__0(v_xs_192_, v___x_193_);
v___x_195_ = l_List_lengthTR___redArg(v___x_194_);
lean_dec(v___x_194_);
return v___x_195_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_halves(lean_object* v_x_196_, lean_object* v_x_197_){
_start:
{
lean_object* v_zero_198_; uint8_t v_isZero_199_; 
v_zero_198_ = lean_unsigned_to_nat(0u);
v_isZero_199_ = lean_nat_dec_eq(v_x_197_, v_zero_198_);
if (v_isZero_199_ == 1)
{
lean_object* v___x_200_; 
lean_dec(v_x_196_);
v___x_200_ = lean_box(0);
return v___x_200_;
}
else
{
lean_object* v_one_201_; lean_object* v_n_202_; lean_object* v___x_203_; lean_object* v___x_204_; lean_object* v___x_205_; 
v_one_201_ = lean_unsigned_to_nat(1u);
v_n_202_ = lean_nat_sub(v_x_197_, v_one_201_);
v___x_203_ = lean_nat_shiftr(v_x_196_, v_one_201_);
v___x_204_ = lp_eval__proofs_EvalProofs_halves(v___x_203_, v_n_202_);
lean_dec(v_n_202_);
v___x_205_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_205_, 0, v_x_196_);
lean_ctor_set(v___x_205_, 1, v___x_204_);
return v___x_205_;
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_halves___boxed(lean_object* v_x_206_, lean_object* v_x_207_){
_start:
{
lean_object* v_res_208_; 
v_res_208_ = lp_eval__proofs_EvalProofs_halves(v_x_206_, v_x_207_);
lean_dec(v_x_207_);
return v_res_208_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter___redArg(lean_object* v_x_209_, lean_object* v_x_210_, lean_object* v_h__1_211_, lean_object* v_h__2_212_){
_start:
{
lean_object* v_zero_213_; uint8_t v_isZero_214_; 
v_zero_213_ = lean_unsigned_to_nat(0u);
v_isZero_214_ = lean_nat_dec_eq(v_x_210_, v_zero_213_);
if (v_isZero_214_ == 1)
{
lean_object* v___x_215_; 
lean_dec(v_h__2_212_);
v___x_215_ = lean_apply_1(v_h__1_211_, v_x_209_);
return v___x_215_;
}
else
{
lean_object* v_one_216_; lean_object* v_n_217_; lean_object* v___x_218_; 
lean_dec(v_h__1_211_);
v_one_216_ = lean_unsigned_to_nat(1u);
v_n_217_ = lean_nat_sub(v_x_210_, v_one_216_);
v___x_218_ = lean_apply_2(v_h__2_212_, v_x_209_, v_n_217_);
return v___x_218_;
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter___redArg___boxed(lean_object* v_x_219_, lean_object* v_x_220_, lean_object* v_h__1_221_, lean_object* v_h__2_222_){
_start:
{
lean_object* v_res_223_; 
v_res_223_ = lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter___redArg(v_x_219_, v_x_220_, v_h__1_221_, v_h__2_222_);
lean_dec(v_x_220_);
return v_res_223_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter(lean_object* v_motive_224_, lean_object* v_x_225_, lean_object* v_x_226_, lean_object* v_h__1_227_, lean_object* v_h__2_228_){
_start:
{
lean_object* v_zero_229_; uint8_t v_isZero_230_; 
v_zero_229_ = lean_unsigned_to_nat(0u);
v_isZero_230_ = lean_nat_dec_eq(v_x_226_, v_zero_229_);
if (v_isZero_230_ == 1)
{
lean_object* v___x_231_; 
lean_dec(v_h__2_228_);
v___x_231_ = lean_apply_1(v_h__1_227_, v_x_225_);
return v___x_231_;
}
else
{
lean_object* v_one_232_; lean_object* v_n_233_; lean_object* v___x_234_; 
lean_dec(v_h__1_227_);
v_one_232_ = lean_unsigned_to_nat(1u);
v_n_233_ = lean_nat_sub(v_x_226_, v_one_232_);
v___x_234_ = lean_apply_2(v_h__2_228_, v_x_225_, v_n_233_);
return v___x_234_;
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter___boxed(lean_object* v_motive_235_, lean_object* v_x_236_, lean_object* v_x_237_, lean_object* v_h__1_238_, lean_object* v_h__2_239_){
_start:
{
lean_object* v_res_240_; 
v_res_240_ = lp_eval__proofs___private_EvalProofs_Cascade_0__EvalProofs_halves_match__1_splitter(v_motive_235_, v_x_236_, v_x_237_, v_h__1_238_, v_h__2_239_);
lean_dec(v_x_237_);
return v_res_240_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_eval__proofs_EvalProofs_Cascade(uint8_t builtin) {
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
