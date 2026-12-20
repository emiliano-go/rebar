// Lean compiler output
// Module: EvalProofs.Equivalence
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
lean_object* l_Repr_addAppParen(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_nat_to_int(lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
lean_object* lean_obj_tag_nat(lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorIdx___impl(uint8_t);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorIdx___impl___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorElim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorElim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorElim(lean_object*, lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t0_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t0_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t0_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t0_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t1_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t1_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t1_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t1_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t2_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t2_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t2_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t2_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t3_elim___redArg(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t3_elim___redArg___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t3_elim(lean_object*, uint8_t, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t3_elim___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_eval__proofs_EvalProofs_Tier_ofNat(lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ofNat___boxed(lean_object*);
LEAN_EXPORT uint8_t lp_eval__proofs_EvalProofs_instDecidableEqTier(uint8_t, uint8_t);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instDecidableEqTier___boxed(lean_object*, lean_object*);
static const lean_string_object lp_eval__proofs_EvalProofs_instReprTier_repr___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "EvalProofs.Tier.t0"};
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__0 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__0_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprTier_repr___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__0_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__1 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__1_value;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprTier_repr___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "EvalProofs.Tier.t1"};
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__2 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__2_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprTier_repr___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__2_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__3 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__3_value;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprTier_repr___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "EvalProofs.Tier.t2"};
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__4 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__4_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprTier_repr___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__4_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__5 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__5_value;
static const lean_string_object lp_eval__proofs_EvalProofs_instReprTier_repr___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "EvalProofs.Tier.t3"};
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__6 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__6_value;
static const lean_ctor_object lp_eval__proofs_EvalProofs_instReprTier_repr___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__6_value)}};
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__7 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__7_value;
static lean_once_cell_t lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8;
static lean_once_cell_t lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9;
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr(uint8_t, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_eval__proofs_EvalProofs_instReprTier___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_eval__proofs_EvalProofs_instReprTier_repr___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_eval__proofs_EvalProofs_instReprTier___closed__0 = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier___closed__0_value;
LEAN_EXPORT const lean_object* lp_eval__proofs_EvalProofs_instReprTier = (const lean_object*)&lp_eval__proofs_EvalProofs_instReprTier___closed__0_value;
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_certifies(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Equivalence_0__EvalProofs_certifies_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Equivalence_0__EvalProofs_certifies_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorIdx___impl(uint8_t v_x_1_){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_2_ = lean_box(v_x_1_);
v___x_3_ = lean_obj_tag_nat(v___x_2_);
lean_dec(v___x_2_);
return v___x_3_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorIdx___impl___boxed(lean_object* v_x_4_){
_start:
{
uint8_t v_x_4__boxed_5_; lean_object* v_res_6_; 
v_x_4__boxed_5_ = lean_unbox(v_x_4_);
v_res_6_ = lp_eval__proofs_EvalProofs_Tier_ctorIdx___impl(v_x_4__boxed_5_);
return v_res_6_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorElim___redArg(lean_object* v_k_7_){
_start:
{
lean_inc(v_k_7_);
return v_k_7_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorElim___redArg___boxed(lean_object* v_k_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_eval__proofs_EvalProofs_Tier_ctorElim___redArg(v_k_8_);
lean_dec(v_k_8_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorElim(lean_object* v_motive_10_, lean_object* v_ctorIdx_11_, uint8_t v_t_12_, lean_object* v_h_13_, lean_object* v_k_14_){
_start:
{
lean_inc(v_k_14_);
return v_k_14_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ctorElim___boxed(lean_object* v_motive_15_, lean_object* v_ctorIdx_16_, lean_object* v_t_17_, lean_object* v_h_18_, lean_object* v_k_19_){
_start:
{
uint8_t v_t_boxed_20_; lean_object* v_res_21_; 
v_t_boxed_20_ = lean_unbox(v_t_17_);
v_res_21_ = lp_eval__proofs_EvalProofs_Tier_ctorElim(v_motive_15_, v_ctorIdx_16_, v_t_boxed_20_, v_h_18_, v_k_19_);
lean_dec(v_k_19_);
lean_dec(v_ctorIdx_16_);
return v_res_21_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t0_elim___redArg(lean_object* v_t0_22_){
_start:
{
lean_inc(v_t0_22_);
return v_t0_22_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t0_elim___redArg___boxed(lean_object* v_t0_23_){
_start:
{
lean_object* v_res_24_; 
v_res_24_ = lp_eval__proofs_EvalProofs_Tier_t0_elim___redArg(v_t0_23_);
lean_dec(v_t0_23_);
return v_res_24_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t0_elim(lean_object* v_motive_25_, uint8_t v_t_26_, lean_object* v_h_27_, lean_object* v_t0_28_){
_start:
{
lean_inc(v_t0_28_);
return v_t0_28_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t0_elim___boxed(lean_object* v_motive_29_, lean_object* v_t_30_, lean_object* v_h_31_, lean_object* v_t0_32_){
_start:
{
uint8_t v_t_boxed_33_; lean_object* v_res_34_; 
v_t_boxed_33_ = lean_unbox(v_t_30_);
v_res_34_ = lp_eval__proofs_EvalProofs_Tier_t0_elim(v_motive_29_, v_t_boxed_33_, v_h_31_, v_t0_32_);
lean_dec(v_t0_32_);
return v_res_34_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t1_elim___redArg(lean_object* v_t1_35_){
_start:
{
lean_inc(v_t1_35_);
return v_t1_35_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t1_elim___redArg___boxed(lean_object* v_t1_36_){
_start:
{
lean_object* v_res_37_; 
v_res_37_ = lp_eval__proofs_EvalProofs_Tier_t1_elim___redArg(v_t1_36_);
lean_dec(v_t1_36_);
return v_res_37_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t1_elim(lean_object* v_motive_38_, uint8_t v_t_39_, lean_object* v_h_40_, lean_object* v_t1_41_){
_start:
{
lean_inc(v_t1_41_);
return v_t1_41_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t1_elim___boxed(lean_object* v_motive_42_, lean_object* v_t_43_, lean_object* v_h_44_, lean_object* v_t1_45_){
_start:
{
uint8_t v_t_boxed_46_; lean_object* v_res_47_; 
v_t_boxed_46_ = lean_unbox(v_t_43_);
v_res_47_ = lp_eval__proofs_EvalProofs_Tier_t1_elim(v_motive_42_, v_t_boxed_46_, v_h_44_, v_t1_45_);
lean_dec(v_t1_45_);
return v_res_47_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t2_elim___redArg(lean_object* v_t2_48_){
_start:
{
lean_inc(v_t2_48_);
return v_t2_48_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t2_elim___redArg___boxed(lean_object* v_t2_49_){
_start:
{
lean_object* v_res_50_; 
v_res_50_ = lp_eval__proofs_EvalProofs_Tier_t2_elim___redArg(v_t2_49_);
lean_dec(v_t2_49_);
return v_res_50_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t2_elim(lean_object* v_motive_51_, uint8_t v_t_52_, lean_object* v_h_53_, lean_object* v_t2_54_){
_start:
{
lean_inc(v_t2_54_);
return v_t2_54_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t2_elim___boxed(lean_object* v_motive_55_, lean_object* v_t_56_, lean_object* v_h_57_, lean_object* v_t2_58_){
_start:
{
uint8_t v_t_boxed_59_; lean_object* v_res_60_; 
v_t_boxed_59_ = lean_unbox(v_t_56_);
v_res_60_ = lp_eval__proofs_EvalProofs_Tier_t2_elim(v_motive_55_, v_t_boxed_59_, v_h_57_, v_t2_58_);
lean_dec(v_t2_58_);
return v_res_60_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t3_elim___redArg(lean_object* v_t3_61_){
_start:
{
lean_inc(v_t3_61_);
return v_t3_61_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t3_elim___redArg___boxed(lean_object* v_t3_62_){
_start:
{
lean_object* v_res_63_; 
v_res_63_ = lp_eval__proofs_EvalProofs_Tier_t3_elim___redArg(v_t3_62_);
lean_dec(v_t3_62_);
return v_res_63_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t3_elim(lean_object* v_motive_64_, uint8_t v_t_65_, lean_object* v_h_66_, lean_object* v_t3_67_){
_start:
{
lean_inc(v_t3_67_);
return v_t3_67_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_t3_elim___boxed(lean_object* v_motive_68_, lean_object* v_t_69_, lean_object* v_h_70_, lean_object* v_t3_71_){
_start:
{
uint8_t v_t_boxed_72_; lean_object* v_res_73_; 
v_t_boxed_72_ = lean_unbox(v_t_69_);
v_res_73_ = lp_eval__proofs_EvalProofs_Tier_t3_elim(v_motive_68_, v_t_boxed_72_, v_h_70_, v_t3_71_);
lean_dec(v_t3_71_);
return v_res_73_;
}
}
LEAN_EXPORT uint8_t lp_eval__proofs_EvalProofs_Tier_ofNat(lean_object* v_n_74_){
_start:
{
lean_object* v___x_75_; uint8_t v___x_76_; 
v___x_75_ = lean_unsigned_to_nat(1u);
v___x_76_ = lean_nat_dec_le(v_n_74_, v___x_75_);
if (v___x_76_ == 0)
{
lean_object* v___x_77_; uint8_t v___x_78_; 
v___x_77_ = lean_unsigned_to_nat(2u);
v___x_78_ = lean_nat_dec_le(v_n_74_, v___x_77_);
if (v___x_78_ == 0)
{
uint8_t v___x_79_; 
v___x_79_ = 3;
return v___x_79_;
}
else
{
uint8_t v___x_80_; 
v___x_80_ = 2;
return v___x_80_;
}
}
else
{
lean_object* v___x_81_; uint8_t v___x_82_; 
v___x_81_ = lean_unsigned_to_nat(0u);
v___x_82_ = lean_nat_dec_le(v_n_74_, v___x_81_);
if (v___x_82_ == 0)
{
uint8_t v___x_83_; 
v___x_83_ = 1;
return v___x_83_;
}
else
{
uint8_t v___x_84_; 
v___x_84_ = 0;
return v___x_84_;
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_Tier_ofNat___boxed(lean_object* v_n_85_){
_start:
{
uint8_t v_res_86_; lean_object* v_r_87_; 
v_res_86_ = lp_eval__proofs_EvalProofs_Tier_ofNat(v_n_85_);
lean_dec(v_n_85_);
v_r_87_ = lean_box(v_res_86_);
return v_r_87_;
}
}
LEAN_EXPORT uint8_t lp_eval__proofs_EvalProofs_instDecidableEqTier(uint8_t v_x_88_, uint8_t v_y_89_){
_start:
{
lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; uint8_t v___x_94_; 
v___x_90_ = lean_box(v_x_88_);
v___x_91_ = lean_obj_tag_nat(v___x_90_);
lean_dec(v___x_90_);
v___x_92_ = lean_box(v_y_89_);
v___x_93_ = lean_obj_tag_nat(v___x_92_);
lean_dec(v___x_92_);
v___x_94_ = lean_nat_dec_eq(v___x_91_, v___x_93_);
return v___x_94_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instDecidableEqTier___boxed(lean_object* v_x_95_, lean_object* v_y_96_){
_start:
{
uint8_t v_x_23__boxed_97_; uint8_t v_y_24__boxed_98_; uint8_t v_res_99_; lean_object* v_r_100_; 
v_x_23__boxed_97_ = lean_unbox(v_x_95_);
v_y_24__boxed_98_ = lean_unbox(v_y_96_);
v_res_99_ = lp_eval__proofs_EvalProofs_instDecidableEqTier(v_x_23__boxed_97_, v_y_24__boxed_98_);
v_r_100_ = lean_box(v_res_99_);
return v_r_100_;
}
}
static lean_object* _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8(void){
_start:
{
lean_object* v___x_113_; lean_object* v___x_114_; 
v___x_113_ = lean_unsigned_to_nat(2u);
v___x_114_ = lean_nat_to_int(v___x_113_);
return v___x_114_;
}
}
static lean_object* _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9(void){
_start:
{
lean_object* v___x_115_; lean_object* v___x_116_; 
v___x_115_ = lean_unsigned_to_nat(1u);
v___x_116_ = lean_nat_to_int(v___x_115_);
return v___x_116_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr(uint8_t v_x_117_, lean_object* v_prec_118_){
_start:
{
lean_object* v___y_120_; lean_object* v___y_127_; lean_object* v___y_134_; lean_object* v___y_141_; 
switch(v_x_117_)
{
case 0:
{
lean_object* v___x_147_; uint8_t v___x_148_; 
v___x_147_ = lean_unsigned_to_nat(1024u);
v___x_148_ = lean_nat_dec_le(v___x_147_, v_prec_118_);
if (v___x_148_ == 0)
{
lean_object* v___x_149_; 
v___x_149_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8, &lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8_once, _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8);
v___y_120_ = v___x_149_;
goto v___jp_119_;
}
else
{
lean_object* v___x_150_; 
v___x_150_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9, &lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9_once, _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9);
v___y_120_ = v___x_150_;
goto v___jp_119_;
}
}
case 1:
{
lean_object* v___x_151_; uint8_t v___x_152_; 
v___x_151_ = lean_unsigned_to_nat(1024u);
v___x_152_ = lean_nat_dec_le(v___x_151_, v_prec_118_);
if (v___x_152_ == 0)
{
lean_object* v___x_153_; 
v___x_153_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8, &lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8_once, _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8);
v___y_127_ = v___x_153_;
goto v___jp_126_;
}
else
{
lean_object* v___x_154_; 
v___x_154_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9, &lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9_once, _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9);
v___y_127_ = v___x_154_;
goto v___jp_126_;
}
}
case 2:
{
lean_object* v___x_155_; uint8_t v___x_156_; 
v___x_155_ = lean_unsigned_to_nat(1024u);
v___x_156_ = lean_nat_dec_le(v___x_155_, v_prec_118_);
if (v___x_156_ == 0)
{
lean_object* v___x_157_; 
v___x_157_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8, &lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8_once, _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8);
v___y_134_ = v___x_157_;
goto v___jp_133_;
}
else
{
lean_object* v___x_158_; 
v___x_158_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9, &lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9_once, _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9);
v___y_134_ = v___x_158_;
goto v___jp_133_;
}
}
default: 
{
lean_object* v___x_159_; uint8_t v___x_160_; 
v___x_159_ = lean_unsigned_to_nat(1024u);
v___x_160_ = lean_nat_dec_le(v___x_159_, v_prec_118_);
if (v___x_160_ == 0)
{
lean_object* v___x_161_; 
v___x_161_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8, &lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8_once, _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__8);
v___y_141_ = v___x_161_;
goto v___jp_140_;
}
else
{
lean_object* v___x_162_; 
v___x_162_ = lean_obj_once(&lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9, &lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9_once, _init_lp_eval__proofs_EvalProofs_instReprTier_repr___closed__9);
v___y_141_ = v___x_162_;
goto v___jp_140_;
}
}
}
v___jp_119_:
{
lean_object* v___x_121_; lean_object* v___x_122_; uint8_t v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_121_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprTier_repr___closed__1));
lean_inc(v___y_120_);
v___x_122_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_122_, 0, v___y_120_);
lean_ctor_set(v___x_122_, 1, v___x_121_);
v___x_123_ = 0;
v___x_124_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_124_, 0, v___x_122_);
lean_ctor_set_uint8(v___x_124_, sizeof(void*)*1, v___x_123_);
v___x_125_ = l_Repr_addAppParen(v___x_124_, v_prec_118_);
return v___x_125_;
}
v___jp_126_:
{
lean_object* v___x_128_; lean_object* v___x_129_; uint8_t v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; 
v___x_128_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprTier_repr___closed__3));
lean_inc(v___y_127_);
v___x_129_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_129_, 0, v___y_127_);
lean_ctor_set(v___x_129_, 1, v___x_128_);
v___x_130_ = 0;
v___x_131_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_131_, 0, v___x_129_);
lean_ctor_set_uint8(v___x_131_, sizeof(void*)*1, v___x_130_);
v___x_132_ = l_Repr_addAppParen(v___x_131_, v_prec_118_);
return v___x_132_;
}
v___jp_133_:
{
lean_object* v___x_135_; lean_object* v___x_136_; uint8_t v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_135_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprTier_repr___closed__5));
lean_inc(v___y_134_);
v___x_136_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_136_, 0, v___y_134_);
lean_ctor_set(v___x_136_, 1, v___x_135_);
v___x_137_ = 0;
v___x_138_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_138_, 0, v___x_136_);
lean_ctor_set_uint8(v___x_138_, sizeof(void*)*1, v___x_137_);
v___x_139_ = l_Repr_addAppParen(v___x_138_, v_prec_118_);
return v___x_139_;
}
v___jp_140_:
{
lean_object* v___x_142_; lean_object* v___x_143_; uint8_t v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; 
v___x_142_ = ((lean_object*)(lp_eval__proofs_EvalProofs_instReprTier_repr___closed__7));
lean_inc(v___y_141_);
v___x_143_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_143_, 0, v___y_141_);
lean_ctor_set(v___x_143_, 1, v___x_142_);
v___x_144_ = 0;
v___x_145_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_145_, 0, v___x_143_);
lean_ctor_set_uint8(v___x_145_, sizeof(void*)*1, v___x_144_);
v___x_146_ = l_Repr_addAppParen(v___x_145_, v_prec_118_);
return v___x_146_;
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_instReprTier_repr___boxed(lean_object* v_x_163_, lean_object* v_prec_164_){
_start:
{
uint8_t v_x_225__boxed_165_; lean_object* v_res_166_; 
v_x_225__boxed_165_ = lean_unbox(v_x_163_);
v_res_166_ = lp_eval__proofs_EvalProofs_instReprTier_repr(v_x_225__boxed_165_, v_prec_164_);
lean_dec(v_prec_164_);
return v_res_166_;
}
}
LEAN_EXPORT lean_object* lp_eval__proofs_EvalProofs_certifies(lean_object* v_check_169_, lean_object* v_x_170_, lean_object* v_x_171_, lean_object* v_x_172_){
_start:
{
if (lean_obj_tag(v_x_170_) == 0)
{
lean_object* v___x_173_; 
lean_dec_ref(v_x_172_);
lean_dec_ref(v_x_171_);
lean_dec_ref(v_check_169_);
v___x_173_ = lean_box(0);
return v___x_173_;
}
else
{
lean_object* v_head_174_; lean_object* v_tail_175_; lean_object* v___x_176_; uint8_t v___x_177_; 
v_head_174_ = lean_ctor_get(v_x_170_, 0);
lean_inc_n(v_head_174_, 2);
v_tail_175_ = lean_ctor_get(v_x_170_, 1);
lean_inc(v_tail_175_);
lean_dec_ref_known(v_x_170_, 2);
lean_inc_ref(v_check_169_);
lean_inc_ref(v_x_172_);
lean_inc_ref(v_x_171_);
v___x_176_ = lean_apply_3(v_check_169_, v_head_174_, v_x_171_, v_x_172_);
v___x_177_ = lean_unbox(v___x_176_);
if (v___x_177_ == 0)
{
lean_dec(v_head_174_);
v_x_170_ = v_tail_175_;
goto _start;
}
else
{
lean_object* v___x_179_; 
lean_dec(v_tail_175_);
lean_dec_ref(v_x_172_);
lean_dec_ref(v_x_171_);
lean_dec_ref(v_check_169_);
v___x_179_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_179_, 0, v_head_174_);
return v___x_179_;
}
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Equivalence_0__EvalProofs_certifies_match__1_splitter___redArg(lean_object* v_x_180_, lean_object* v_x_181_, lean_object* v_x_182_, lean_object* v_h__1_183_, lean_object* v_h__2_184_){
_start:
{
if (lean_obj_tag(v_x_180_) == 0)
{
lean_object* v___x_185_; 
lean_dec(v_h__2_184_);
v___x_185_ = lean_apply_2(v_h__1_183_, v_x_181_, v_x_182_);
return v___x_185_;
}
else
{
lean_object* v_head_186_; lean_object* v_tail_187_; lean_object* v___x_188_; 
lean_dec(v_h__1_183_);
v_head_186_ = lean_ctor_get(v_x_180_, 0);
lean_inc(v_head_186_);
v_tail_187_ = lean_ctor_get(v_x_180_, 1);
lean_inc(v_tail_187_);
lean_dec_ref_known(v_x_180_, 2);
v___x_188_ = lean_apply_4(v_h__2_184_, v_head_186_, v_tail_187_, v_x_181_, v_x_182_);
return v___x_188_;
}
}
}
LEAN_EXPORT lean_object* lp_eval__proofs___private_EvalProofs_Equivalence_0__EvalProofs_certifies_match__1_splitter(lean_object* v_motive_189_, lean_object* v_x_190_, lean_object* v_x_191_, lean_object* v_x_192_, lean_object* v_h__1_193_, lean_object* v_h__2_194_){
_start:
{
if (lean_obj_tag(v_x_190_) == 0)
{
lean_object* v___x_195_; 
lean_dec(v_h__2_194_);
v___x_195_ = lean_apply_2(v_h__1_193_, v_x_191_, v_x_192_);
return v___x_195_;
}
else
{
lean_object* v_head_196_; lean_object* v_tail_197_; lean_object* v___x_198_; 
lean_dec(v_h__1_193_);
v_head_196_ = lean_ctor_get(v_x_190_, 0);
lean_inc(v_head_196_);
v_tail_197_ = lean_ctor_get(v_x_190_, 1);
lean_inc(v_tail_197_);
lean_dec_ref_known(v_x_190_, 2);
v___x_198_ = lean_apply_4(v_h__2_194_, v_head_196_, v_tail_197_, v_x_191_, v_x_192_);
return v___x_198_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_eval__proofs_EvalProofs_Equivalence(uint8_t builtin) {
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
