from .__ilshift__ import __ilshift__
from .__irshift__ import __irshift__
from .__rshift__ import __rshift__, __rshift___out
from .__xor__ import xor, xor_, xor_scalar, xor_scalar_, xor_scalar_tensor
from ._add_relu import _add_relu
from ._add_relu_ import _add_relu_
from ._addmm_activation import _addmm_activation
from ._aminmax import _aminmax, _aminmax_out
from ._amp_foreach_non_finite_check_and_unscale_ import (
    _amp_foreach_non_finite_check_and_unscale_,
)
from ._amp_update_scale_ import _amp_update_scale_
from ._batch_norm_impl_index import batch_norm_impl_index as _batch_norm_impl_index
from ._batch_norm_impl_index_backward import _batch_norm_impl_index_backward
from ._batch_norm_no_update import _batch_norm_no_update
from ._batch_norm_with_update import _batch_norm_with_update
from ._batch_norm_with_update_functional import _batch_norm_with_update_functional
from ._chunk_cat import chunk_cat
from ._compute_linear_combination import (
    _compute_linear_combination,
    _compute_linear_combination_out,
)
from ._conj import _conj
from ._conj_copy import _conj_copy, _conj_copy_out
from ._cslt_sparse_mm import _cslt_sparse_mm
from ._ctc_loss import _ctc_loss
from ._ctc_loss_backward import _ctc_loss_backward
from ._cummin_helper import _cummin_helper
from ._dyn_quant_matmul_4bit import _dyn_quant_matmul_4bit
from ._euclidean_dist import _euclidean_dist
from ._fake_quantize_learnable_per_channel_affine import (
    _fake_quantize_learnable_per_channel_affine,
)
from ._fake_quantize_learnable_per_channel_affine_backward import (
    _fake_quantize_learnable_per_channel_affine_backward,
)
from ._fake_quantize_learnable_per_tensor_affine import (
    _fake_quantize_learnable_per_tensor_affine,
)
from ._fake_quantize_learnable_per_tensor_affine_backward import (
    _fake_quantize_learnable_per_tensor_affine_backward,
)
from ._fake_quantize_per_tensor_affine_cachemask_tensor_qparams import (
    _fake_quantize_per_tensor_affine_cachemask_tensor_qparams,
)
from ._fill_mem_eff_dropout_mask_ import _fill_mem_eff_dropout_mask_
from ._foreach_binary import (
    _foreach_copy,
    _foreach_copy_,
    _foreach_pow_ScalarAndTensor,
    registered_wrappers,
)
from ._foreach_complex_math import (
    c_acos,
    c_asin,
    c_atan,
    c_cos,
    c_cosh,
    c_div,
    c_exp,
    c_expm1,
    c_log,
    c_log10,
    c_log1p,
    c_log2,
    c_mul,
    c_neg,
    c_reciprocal,
    c_rsqrt,
    c_sigmoid,
    c_sin,
    c_sinh,
    c_sqrt,
    c_tan,
    c_tanh,
)
from ._foreach_reduction import (
    _foreach_max,
    _foreach_norm,
    _foreach_zero,
    _foreach_zero_,
)
from ._foreach_unary import (
    _foreach_abs,
    _foreach_abs_,
    _foreach_acos,
    _foreach_acos_,
    _foreach_asin,
    _foreach_asin_,
    _foreach_atan,
    _foreach_atan_,
    _foreach_ceil,
    _foreach_ceil_,
    _foreach_cos,
    _foreach_cos_,
    _foreach_cosh,
    _foreach_cosh_,
    _foreach_erf,
    _foreach_erf_,
    _foreach_erfc,
    _foreach_erfc_,
    _foreach_exp,
    _foreach_exp_,
    _foreach_expm1,
    _foreach_expm1_,
    _foreach_floor,
    _foreach_floor_,
    _foreach_frac,
    _foreach_frac_,
    _foreach_lgamma,
    _foreach_lgamma_,
    _foreach_log,
    _foreach_log10,
    _foreach_log10_,
    _foreach_log1p,
    _foreach_log1p_,
    _foreach_log2,
    _foreach_log2_,
    _foreach_log_,
    _foreach_neg,
    _foreach_neg_,
    _foreach_reciprocal,
    _foreach_reciprocal_,
    _foreach_round,
    _foreach_round_,
    _foreach_rsqrt,
    _foreach_rsqrt_,
    _foreach_sigmoid,
    _foreach_sigmoid_,
    _foreach_sign,
    _foreach_sign_,
    _foreach_sin,
    _foreach_sin_,
    _foreach_sinh,
    _foreach_sinh_,
    _foreach_sqrt,
    _foreach_sqrt_,
    _foreach_tan,
    _foreach_tan_,
    _foreach_tanh,
    _foreach_tanh_,
    _foreach_trunc,
    _foreach_trunc_,
)
from ._functional_sym_constrain_range import _functional_sym_constrain_range
from ._functional_sym_constrain_range_for_size import (
    _functional_sym_constrain_range_for_size,
)
from ._fused_adagrad_ import _fused_adagrad_
from ._fused_adam import _fused_adam, _fused_adam_
from ._fused_adamw_ import _fused_adamw, _fused_adamw_
from ._fused_dropout import _fused_dropout
from ._fused_moving_avg_obs_fq_helper import _fused_moving_avg_obs_fq_helper
from ._fused_rms_norm import (
    _fused_rms_norm,
    _fused_rms_norm_backward,
    _fused_rms_norm_forward,
)
from ._fused_sgd_ import _fused_sgd_
from ._histogramdd_from_bin_cts import (
    _histogramdd_from_bin_cts,
    _histogramdd_from_bin_cts_out,
)
from ._histogramdd_from_bin_tensors import (
    _histogramdd_from_bin_tensors,
    _histogramdd_from_bin_tensors_out,
)
from ._is_all_true import _is_all_true
from ._is_any_true import _is_any_true
from ._list_to_tensor import _list_to_tensor
from ._logcumsumexp import _logcumsumexp, _logcumsumexp_out
from ._masked_scale import _masked_scale
from ._masked_softmax import _masked_softmax
from ._masked_softmax_backward import _masked_softmax_backward
from ._native_batch_norm_legit_functional import _native_batch_norm_legit_functional
from ._native_batch_norm_legit_no_training import _native_batch_norm_legit_no_training
from ._neg_view_copy import _neg_view_copy, _neg_view_copy_out
from ._nested_sum_backward import _nested_sum_backward
from ._new_zeros_with_same_feature_meta import _new_zeros_with_same_feature_meta
from ._pad_circular import _pad_circular
from ._pad_enum import _pad_enum
from ._pad_packed_sequence import _pad_packed_sequence
from ._pdist_backward import _pdist_backward
from ._pdist_forward import _pdist_forward
from ._philox_normal_ import _philox_normal_
from ._prelu_kernel import _prelu_kernel
from ._prelu_kernel_backward import _prelu_kernel_backward
from ._reshape_alias_copy import _reshape_alias_copy
from ._reshape_copy import _reshape_copy
from ._reshape_from_tensor import _reshape_from_tensor
from ._resize_output import _resize_output, _resize_output_
from ._rowwise_prune import _rowwise_prune
from ._safe_softmax import _safe_softmax
from ._scaled_grouped_mm_v2 import _scaled_grouped_mm_v2
from ._scaled_mm_v2 import _scaled_mm_v2
from ._sparse_addmm import _sparse_addmm
from ._sparse_mm import _sparse_mm
from ._sparse_mm_reduce_impl import _sparse_mm_reduce_impl
from ._sparse_mm_reduce_impl_backward import _sparse_mm_reduce_impl_backward
from ._sparse_semi_structured_addmm import _sparse_semi_structured_addmm
from ._sparse_semi_structured_mm import _sparse_semi_structured_mm
from ._sparse_sparse_matmul import _sparse_sparse_matmul, _sparse_sparse_matmul_out
from ._sparse_sum import (
    _sparse_sum,
    _sparse_sum_dim,
    _sparse_sum_dim_dtype,
    _sparse_sum_dim_out,
    _sparse_sum_dtype,
)
from ._sparse_sum_backward import _sparse_sum_backward, _sparse_sum_backward_out
from ._stack import _stack
from ._standard_gamma import standard_gamma
from ._standard_gamma_grad import standard_gamma_grad
from ._transform_bias_rescale_qkv import _transform_bias_rescale_qkv
from ._unsafe_masked_index import _unsafe_masked_index
from ._unsafe_masked_index_put_accumulate import _unsafe_masked_index_put_accumulate
from ._upsample_nearest_exact1d import _upsample_nearest_exact1d
from ._validate_sparse_bsc_tensor_args import _validate_sparse_bsc_tensor_args
from ._validate_sparse_compressed_tensor_args import (
    _validate_sparse_compressed_tensor_args,
)
from ._weight_int4pack_mm_with_scales_and_zeros import (
    _weight_int4pack_mm_with_scales_and_zeros,
)
from ._weight_norm import _weight_norm
from ._weight_norm_differentiable_backward import weight_norm_differentiable_backward
from ._wrapped_linear_prepack import _wrapped_linear_prepack
from ._wrapped_quantized_linear_prepacked import _wrapped_quantized_linear_prepacked
from .abs import abs, abs_
from .absolute import absolute
from .acos import acos
from .act_quant import act_quant_triton
from .add import add, add_
from .add_rms_norm import add_rms_norm
from .addbmm import addbmm, addbmm_
from .addcdiv import addcdiv, addcdiv_out
from .addcmul import addcmul, addcmul_out
from .addmm import addmm, addmm_dtype, addmm_dtype_out, addmm_out
from .addmv import addmv, addmv_out
from .addr import addr
from .affine_grid_generator import affine_grid_generator
from .alias import alias, alias_backward
from .alias_copy import alias_copy, alias_copy_out
from .all import all, all_dim, all_dims
from .alpha_dropout import alpha_dropout
from .alpha_dropout_ import alpha_dropout_
from .amax import amax
from .aminmax import aminmax
from .angle import angle
from .any import any, any_dim, any_dims
from .arange import arange, arange_start
from .arccosh import arccosh, arccosh_out
from .arcsinh import arcsinh, arcsinh_out
from .arcsinh_ import arcsinh_
from .arctan2 import arctan2, arctan2_, arctan2_out
from .arctan_ import arctan_
from .arctanh_ import arctanh_
from .argmax import argmax
from .argmin import argmin
from .as_strided_copy import as_strided_copy, as_strided_copy_out
from .asinh import asinh, asinh_out
from .asinh_ import asinh_
from .assert_async import _assert_async
from .atan import atan, atan_
from .atan2 import atan2, atan2_out
from .atleast_1d import atleast_1d
from .atleast_3d import atleast_3d
from .attention import (
    ScaleDotProductAttention,
    flash_attention_forward,
    flash_attn_varlen_func,
    flash_attn_varlen_opt_func,
    scaled_dot_product_attention,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
)
from .avg_pool2d import avg_pool2d, avg_pool2d_backward
from .avg_pool3d import avg_pool3d, avg_pool3d_backward
from .baddbmm import baddbmm, baddbmm_out
from .batch_norm import batch_norm, batch_norm_backward
from .batch_norm_backward_elemt import batch_norm_backward_elemt
from .batch_norm_backward_reduce import batch_norm_backward_reduce
from .batch_norm_elemt import batch_norm_elemt
from .batch_norm_stats import batch_norm_stats
from .batch_norm_update_stats import batch_norm_update_stats
from .beam_search_score import beam_search_score, beam_search_score_
from .bernoulli_ import bernoulli_
from .bf16_paged_mqa_logits import bf16_paged_mqa_logits
from .bilinear import bilinear
from .binary_cross_entropy_backward import binary_cross_entropy_backward
from .bincount import bincount
from .bitwise_and import (
    bitwise_and_scalar,
    bitwise_and_scalar_,
    bitwise_and_scalar_tensor,
    bitwise_and_tensor,
    bitwise_and_tensor_,
)
from .bitwise_left_shift import bitwise_left_shift
from .bitwise_not import bitwise_not, bitwise_not_
from .bitwise_or import (
    bitwise_or_scalar,
    bitwise_or_scalar_,
    bitwise_or_scalar_tensor,
    bitwise_or_tensor,
    bitwise_or_tensor_,
)
from .bitwise_right_shift import bitwise_right_shift
from .block_diag import block_diag
from .bmm import bmm, bmm_out
from .bmm_w8a8 import bmm_w8a8
from .bmm_w8a8_fp8 import bmm_w8a8_fp8
from .cartesian_prod import run as cartesian_prod
from .cast_Byte import cast_Byte
from .cast_Char import cast_Char
from .cast_Double import cast_Double
from .cast_Float import cast_Float
from .cast_Half import cast_Half
from .cast_Int import cast_Int
from .cast_Long import cast_Long
from .cast_Short import cast_Short
from .cat import cat, cat_out
from .cdist import _cdist_backward, _cdist_forward, cdist
from .ceil import ceil, ceil_, ceil_out
from .celu import celu, celu_
from .chain_matmul import chain_matmul, chain_matmul_out
from .chalf import chalf
from .channel_shuffle import channel_shuffle
from .choose_qparams_optimized import choose_qparams_optimized
from .clamp import (
    clamp,
    clamp_,
    clamp_min,
    clamp_min_,
    clamp_tensor,
    clamp_tensor_,
)
from .clamp_max import clamp_max, clamp_max_, clamp_max_out
from .clip import clip, clip_
from .clone import clone
from .col2im import col2im
from .column_stack import column_stack, column_stack_out
from .combinations import combinations
from .concat_and_cache_mla import concat_and_cache_mla
from .concatenate import concatenate
from .conj_physical import conj_physical
from .contiguous import contiguous
from .conv1d import conv1d
from .conv2d import conv2d
from .conv3d import conv3d
from .conv_depthwise2d import _conv_depthwise2d
from .conv_transpose1d import conv_transpose1d
from .conv_transpose2d import conv_transpose2d
from .convolution_overrideable_backward import convolution_overrideable_backward
from .copy import copy, copy_
from .copysign import copysign, copysign_out
from .corrcoef import corrcoef
from .cos import cos, cos_
from .cosh import cosh, cosh_, cosh_out
from .count_nonzero import count_nonzero
from .cov import cov
from .ctc_loss import ctc_loss
from .cudnn_batch_norm_backward import cudnn_batch_norm_backward
from .cudnn_convolution import cudnn_convolution
from .cudnn_convolution_add_relu import cudnn_convolution_add_relu
from .cudnn_convolution_relu import cudnn_convolution_relu
from .cudnn_ctc_loss import cudnn_ctc_loss
from .cummax import cummax
from .cummin import cummin
from .cumprod import cumprod, cumprod_
from .cumsum import cumsum, cumsum_out, normed_cumsum
from .cumsum_backward import cumsum_backward
from .cumulative_trapezoid import cumulative_trapezoid
from .deg2rad_backward import deg2rad_backward
from .dequantize import dequantize
from .dgeglu import dgeglu
from .diag import diag
from .diag_embed import diag_embed
from .diag_embed_backward import diag_embed_backward
from .diagflat import diagflat
from .diagonal import diagonal_backward
from .diagonal_copy import diagonal_copy
from .diagonal_scatter_backward import diagonal_scatter_backward
from .diff import diff
from .digamma_ import digamma_
from .dim_arange import _dim_arange
from .dist import dist
from .div import (
    div_mode,
    div_mode_,
    floor_divide,
    floor_divide_,
    true_divide,
    true_divide_,
    true_divide_out,
)
from .dot import dot
from .dreglu import dreglu
from .dropout import dropout, dropout_backward
from .dropout_ import dropout_
from .dstack import dstack
from .dswiglu import dswiglu
from .elu import elu, elu_, elu_backward
from .embedding import embedding, embedding_backward
from .embedding_dense_backward import embedding_dense_backward
from .empty import empty
from .empty_permuted import empty_permuted
from .eq import eq, eq_scalar, equal
from .erf import erf, erf_
from .erfinv_ import erfinv, erfinv_, erfinv_out
from .exp import exp, exp_, exp_out
from .exp2 import exp2, exp2_
from .expm1 import expm1, expm1_, expm1_out
from .exponential_ import exponential_
from .eye import eye
from .eye_m import eye_m
from .fake_quantize_per_channel_affine import fake_quantize_per_channel_affine
from .fake_quantize_per_channel_affine_cachemask import (
    fake_quantize_per_channel_affine_cachemask,
    fake_quantize_per_channel_affine_cachemask_out,
)
from .fake_quantize_per_channel_affine_cachemask_backward import (
    fake_quantize_per_channel_affine_cachemask_backward,
)
from .fake_quantize_per_tensor_affine import fake_quantize_per_tensor_affine
from .fake_quantize_per_tensor_affine_cachemask import (
    fake_quantize_per_tensor_affine_cachemask,
    fake_quantize_per_tensor_affine_cachemask_out,
)
from .fake_quantize_per_tensor_affine_cachemask_backward import (
    fake_quantize_per_tensor_affine_cachemask_backward,
)
from .feature_alpha_dropout import feature_alpha_dropout
from .feature_alpha_dropout_ import feature_alpha_dropout_
from .feature_dropout import feature_dropout, feature_dropout_
from .fft import fft
from .fill import (
    fill_scalar,
    fill_scalar_,
    fill_scalar_out,
    fill_tensor,
    fill_tensor_,
    fill_tensor_out,
)
from .fill_diagonal_ import fill_diagonal_
from .flash_api import mha_fwd
from .flatten_dense_tensors import flatten_dense_tensors
from .flip import flip
from .fliplr import fliplr
from .flipud import flipud
from .floor_ import floor_
from .fmin import fmin, fmin_out
from .fmod import fmod_scalar, fmod_scalar_, fmod_tensor, fmod_tensor_
from .fp8_matmul import fp8_matmul
from .fp8_mqa_logits import fp8_mqa_logits
from .fp8_paged_mqa_logits import fp8_paged_mqa_logits
from .frexp import frexp
from .full import full
from .full_like import full_like
from .functional_assert_async import _functional_assert_async
from .fused_deepseek_v4_qnorm_rope_kv_rope_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_insert,
)
from .fused_moving_avg_obs_fake_quant import fused_moving_avg_obs_fake_quant
from .fw_primal_copy import _fw_primal_copy, _fw_primal_copy_out
from .gather import gather, gather_backward
from .gcd import gcd, gcd_out
from .ge import ge, ge_scalar
from .geglu import geglu
from .gelu import gelu, gelu_, gelu_backward
from .gelu_and_mul import gelu_and_mul
from .gemma_rms_norm import gemma_rms_norm
from .ger import ger
from .get_paged_mqa_logits_metadata import get_paged_mqa_logits_metadata
from .get_scheduler_metadata import get_scheduler_metadata
from .glu import glu, glu_backward
from .glu_backward_jvp import glu_backward_jvp
from .glu_jvp import glu_jvp
from .greater import (
    greater,
    greater_out,
    greater_scalar,
    greater_scalar_out,
)
from .grid_sample import grid_sample
from .group_gemm import group_mm
from .grouped_gemm_w8a8 import grouped_gemm_w8a8
from .groupnorm import group_norm, group_norm_backward
from .gt import gt, gt_scalar
from .hadamard_transform import hadamard_transform
from .hardshrink_backward import hardshrink_backward
from .hardsigmoid import hardsigmoid, hardsigmoid_out
from .hardsigmoid_backward import hardsigmoid_backward
from .hardswish_ import hardswish_
from .hardswish_backward import hardswish_backward
from .hardtanh_backward import hardtanh_backward
from .hash_tensor import hash_tensor
from .histc import histc
from .histogram import histogram, histogram_bin_ct, histogram_bins_tensor
from .histogramdd import histogramdd
from .hspmm import hspmm
from .hstack import hstack
from .hypot import hypot, hypot_out
from .i0 import i0, i0_out
from .i0_ import i0_
from .igamma import igamma
from .igamma_ import igamma_
from .igammac import igammac, igammac_out
from .igammac_ import igammac_
from .index import index
from .index_add import index_add, index_add_
from .index_copy_ import index_copy
from .index_put import (
    _index_put_impl_,
    index_put,
    index_put_,
)
from .index_select import index_select
from .infinitely_differentiable_gelu_backward import (
    infinitely_differentiable_gelu_backward,
)
from .inner import inner
from .instance_norm import instance_norm
from .int_mm import int_mm, int_mm_out
from .int_repr import int_repr
from .is_same_size import is_same_size
from .isclose import allclose, isclose
from .isfinite import isfinite
from .isin import isin
from .isinf import isinf
from .isnan import isnan
from .isneginf import isneginf, isneginf_out
from .isposinf import isposinf, isposinf_out
from .isreal import isreal
from .kron import kron
from .layernorm import layer_norm, layer_norm_backward
from .le import le, le_scalar
from .leaky_relu import leaky_relu, leaky_relu_, leaky_relu_out
from .lerp import lerp_scalar, lerp_scalar_, lerp_tensor, lerp_tensor_
from .less_equal import less_equal, less_equal_scalar
from .less_equal_ import less_equal_, less_equal_scalar_
from .lgamma_ import lgamma, lgamma_
from .lift_fresh import lift_fresh
from .lift_fresh_copy import lift_fresh_copy, lift_fresh_copy_out
from .linalg_multi_dot import linalg_multi_dot, linalg_multi_dot_out
from .linalg_norm import linalg_norm
from .linalg_vecdot import linalg_vecdot, linalg_vecdot_out
from .linear import linear
from .linspace import linspace
from .log import log
from .log1p_ import log1p_
from .log10 import log10, log10_, log10_out
from .log_sigmoid import log_sigmoid
from .log_sigmoid_backward import log_sigmoid_backward
from .log_softmax import (
    log_softmax,
    log_softmax_backward,
    log_softmax_backward_out,
    log_softmax_out,
)
from .logaddexp import logaddexp, logaddexp_out
from .logcumsumexp import logcumsumexp, logcumsumexp_out
from .logical_and import logical_and, logical_and_
from .logical_not import logical_not
from .logical_or import logical_or, logical_or_
from .logical_xor import logical_xor
from .logit import logit, logit_out
from .logit_ import logit_
from .logit_backward import logit_backward
from .logspace import logspace
from .logsumexp import logsumexp
from .lt import lt, lt_scalar
from .mT import mT
from .make_dual_copy import _make_dual_copy, _make_dual_copy_out
from .make_per_channel_quantized_tensor import _make_per_channel_quantized_tensor
from .make_per_tensor_quantized_tensor import (
    _make_per_tensor_quantized_tensor,
    _make_per_tensor_quantized_tensor_out,
)
from .margin_ranking_loss import margin_ranking_loss
from .masked_fill import masked_fill, masked_fill_
from .masked_scatter import masked_scatter, masked_scatter_
from .masked_select import masked_select
from .masked_select_backward import masked_select_backward
from .matmul_bias_activation import matmul_bias_activation
from .matmuladd import matmuladd
from .matrix_H import matrix_H
from .max import max, max_dim
from .max_pool2d_with_indices import (
    max_pool2d_backward,
    max_pool2d_with_indices,
)
from .max_pool3d_with_indices import (
    max_pool3d_backward,
    max_pool3d_with_indices,
)
from .maximum import maximum
from .mean import mean, mean_dim
from .median import median, median_dim
from .min import min, min_dim
from .minimum import minimum
from .mish_backward import mish_backward
from .mixed_dtypes_linear import mixed_dtypes_linear
from .mm import mm, mm_out
from .mm_streamk import mm_streamk
from .mode import mode
from .mse_loss import mse_loss
from .mse_loss_backward import mse_loss_backward
from .mul import mul, mul_
from .multi_margin_loss import multi_margin_loss
from .multilabel_margin_loss import multilabel_margin_loss
from .multilabel_margin_loss_backward import multilabel_margin_loss_backward
from .multilabel_margin_loss_forward import multilabel_margin_loss_forward
from .multinomial import multinomial
from .mv import mv
from .mvlgamma import mvlgamma
from .mvlgamma_ import mvlgamma_
from .nan_to_num import nan_to_num
from .nanmedian import nanmedian, nanmedian_dim, nanmedian_dim_values, nanmedian_out
from .nanquantile import (
    nanquantile,
    nanquantile_out,
    nanquantile_scalar,
    nanquantile_scalar_out,
)
from .narrow_copy import narrow_copy
from .native_channel_shuffle import native_channel_shuffle
from .native_group_norm import native_group_norm
from .native_norm import native_norm
from .ne import ne, ne_scalar
from .neg import neg, neg_
from .new_full import new_full
from .new_ones import new_ones
from .new_zeros import new_zeros, new_zeros_out
from .nll_loss2d import nll_loss2d
from .nll_loss_nd import nll_loss_nd_backward, nll_loss_nd_forward
from .nllloss import (
    nll_loss2d_backward,
    nll_loss2d_forward,
    nll_loss_backward,
    nll_loss_forward,
)
from .nonzero import nonzero
from .nonzero_numpy import nonzero_numpy
from .norm_except_dim import norm_except_dim
from .normal import (
    normal_,
    normal_float_tensor,
    normal_tensor_float,
    normal_tensor_tensor,
)
from .numpy_T import numpy_T
from .one_hot import one_hot
from .ones import ones
from .ones_like import ones_like
from .outer import outer
from .pad import constant_pad_nd, pad
from .pad_sequence import pad_sequence
from .pairwise_distance import pairwise_distance
from .pdist import pdist
from .per_token_group_quant_fp8 import (
    SUPPORTED_FP8_DTYPE,
    per_token_group_quant_fp8,
)
from .permute_copy import permute_copy
from .pixel_shuffle import pixel_shuffle
from .pixel_unshuffle import pixel_unshuffle, pixel_unshuffle_out
from .poisson import poisson
from .poisson_nll_loss import poisson_nll_loss
from .polar import polar
from .polygamma import polygamma, polygamma_, polygamma_out
from .pow import (
    pow_scalar,
    pow_tensor_scalar,
    pow_tensor_scalar_,
    pow_tensor_tensor,
    pow_tensor_tensor_,
)
from .prelu import prelu
from .prod import prod, prod_dim
from .quantile import quantile
from .quantize_per_channel import quantize_per_channel, quantize_per_channel_out
from .quantize_per_tensor import quantize_per_tensor, quantize_per_tensor_out
from .quantized_batch_norm import quantized_batch_norm, quantized_batch_norm_out
from .rand import rand
from .rand_like import rand_like
from .randn import randn
from .randn_like import randn_like
from .randperm import randperm
from .range import range
from .ravel import ravel
from .reciprocal import reciprocal, reciprocal_
from .reflection_pad1d import reflection_pad1d, reflection_pad1d_out
from .reflection_pad1d_backward import reflection_pad1d_backward
from .reflection_pad2d import reflection_pad2d, reflection_pad2d_out
from .reflection_pad2d_backward import reflection_pad2d_backward
from .reflection_pad3d import reflection_pad3d, reflection_pad3d_out
from .reflection_pad3d_backward import reflection_pad3d_backward
from .reglu import reglu
from .relu import relu, relu_
from .relu6 import relu6
from .remainder import remainder, remainder_
from .renorm import renorm
from .renorm_ import renorm_
from .repeat import repeat
from .repeat_interleave import (
    repeat_interleave_self_int,
    repeat_interleave_self_tensor,
    repeat_interleave_tensor,
)
from .replication_pad1d import replication_pad1d, replication_pad1d_out
from .replication_pad1d_backward import replication_pad1d_backward
from .replication_pad2d import replication_pad2d, replication_pad2d_out
from .replication_pad2d_backward import (
    replication_pad2d_backward,
    replication_pad2d_backward_grad_input,
)
from .replication_pad3d import replication_pad3d
from .replication_pad3d_backward import replication_pad3d_backward
from .reshape_and_cache_flash import reshape_and_cache_flash
from .reshape_as import reshape_as
from .resize import resize, resize_
from .resize_as import resize_as, resize_as_
from .resolve_conj import resolve_conj
from .resolve_neg import resolve_neg
from .rms_norm import rms_norm, rms_norm_backward, rms_norm_forward
from .rms_norm_w8a16_fp8 import rms_norm_w8a16_fp8
from .roll import roll
from .rot90 import rot90
from .round import round, round_, round_out
from .row_stack import row_stack, row_stack_out
from .rrelu import rrelu
from .rrelu_ import rrelu_
from .rrelu_with_noise import rrelu_with_noise
from .rrelu_with_noise_backward import rrelu_with_noise_backward
from .rrelu_with_noise_functional import rrelu_with_noise_functional
from .rsqrt import rsqrt, rsqrt_
from .rsub import rsub_scalar, rsub_tensor
from .rwkv_ka_fusion import rwkv_ka_fusion
from .rwkv_mm_sparsity import rwkv_mm_sparsity
from .scalar_tensor import scalar_tensor
from .scaled_softmax import scaled_softmax_backward, scaled_softmax_forward
from .scatter import scatter, scatter_
from .scatter_add_ import scatter_add_
from .scatter_reduce_ import scatter_reduce_
from .segment_reduce import (
    _segment_reduce_backward,
    _segment_reduce_backward_out,
    segment_reduce,
    segment_reduce_out,
)
from .select_backward import select_backward
from .select_copy import select_copy
from .select_scatter import select_scatter
from .selu import selu
from .selu_ import selu_
from .sgn_ import sgn_
from .sigmoid import sigmoid, sigmoid_backward
from .signbit import signbit, signbit_out
from .silu import silu, silu_, silu_backward
from .sin import sin, sin_
from .sinh_ import sinh_
from .slice_backward import slice_backward
from .slice_copy import slice_copy, slice_copy_out
from .slice_scatter import slice_scatter
from .smooth_l1_loss import (
    smooth_l1_loss,
    smooth_l1_loss_backward,
    smooth_l1_loss_out,
)
from .soft_margin_loss import soft_margin_loss, soft_margin_loss_out
from .soft_margin_loss_backward import soft_margin_loss_backward
from .softmax import (
    softmax,
    softmax_backward,
    softmax_backward_out,
    softmax_out,
)
from .softplus import softplus
from .softshrink import softshrink, softshrink_out
from .softshrink_backward import softshrink_backward
from .sort import sort, sort_stable
from .sparse_coo_tensor_unsafe import sparse_coo_tensor_unsafe
from .sparse_coo_tensor_with_dims_and_tensors import (
    sparse_coo_tensor_with_dims_and_tensors,
)
from .sparse_csr_prod import sparse_csr_prod
from .sparse_csr_sum import sparse_csr_sum, sparse_csr_sum_out
from .sparse_csr_tensor_unsafe import sparse_csr_tensor_unsafe
from .sparse_resize_and_clear_ import sparse_resize_and_clear_
from .special_airy_ai import special_airy_ai, special_airy_ai_out
from .special_bessel_j0 import special_bessel_j0
from .special_bessel_j1 import special_bessel_j1
from .special_bessel_y0 import special_bessel_y0
from .special_bessel_y1 import special_bessel_y1
from .special_chebyshev_polynomial_t import special_chebyshev_polynomial_t
from .special_chebyshev_polynomial_u import special_chebyshev_polynomial_u
from .special_chebyshev_polynomial_v import special_chebyshev_polynomial_v
from .special_chebyshev_polynomial_w import special_chebyshev_polynomial_w
from .special_entr import special_entr
from .special_erfc import special_erfc
from .special_erfcx import special_erfcx
from .special_erfinv import special_erfinv
from .special_expit import special_expit
from .special_gammainc import special_gammainc
from .special_gammaln import special_gammaln, special_gammaln_out
from .special_hermite_polynomial_h import special_hermite_polynomial_h
from .special_hermite_polynomial_he import special_hermite_polynomial_he
from .special_i0 import special_i0, special_i0_out
from .special_i0e import special_i0e, special_i0e_out
from .special_i1 import special_i1, special_i1_out
from .special_i1e import special_i1e
from .special_laguerre_polynomial_l import special_laguerre_polynomial_l
from .special_legendre_polynomial_p import special_legendre_polynomial_p
from .special_log1p import special_log1p, special_log1p_out
from .special_log_ndtr import special_log_ndtr, special_log_ndtr_
from .special_log_softmax import special_log_softmax
from .special_logit import special_logit, special_logit_out
from .special_logsumexp import special_logsumexp
from .special_modified_bessel_i0 import (
    special_modified_bessel_i0,
    special_modified_bessel_i0_out,
)
from .special_modified_bessel_i1 import (
    special_modified_bessel_i1,
    special_modified_bessel_i1_out,
)
from .special_modified_bessel_k1 import (
    special_modified_bessel_k1,
    special_modified_bessel_k1_out,
)
from .special_ndtr import special_ndtr
from .special_ndtri import special_ndtri
from .special_psi import special_psi, special_psi_out
from .special_round import special_round, special_round_out
from .special_shifted_chebyshev_polynomial_t import (
    special_shifted_chebyshev_polynomial_t,
)
from .special_shifted_chebyshev_polynomial_u import (
    special_shifted_chebyshev_polynomial_u,
    special_shifted_chebyshev_polynomial_u_,
)
from .special_shifted_chebyshev_polynomial_v import (
    special_shifted_chebyshev_polynomial_v,
)
from .special_shifted_chebyshev_polynomial_w import (
    special_shifted_chebyshev_polynomial_w,
)
from .special_sinc import special_sinc
from .special_spherical_bessel_j0 import special_spherical_bessel_j0
from .special_xlog1py import special_xlog1py
from .special_xlogy import special_xlogy, special_xlogy_
from .special_zeta import (
    special_zeta,
    special_zeta_out,
    special_zeta_scalar_tensor,
    special_zeta_scalar_tensor_out,
    special_zeta_tensor_scalar,
    special_zeta_tensor_scalar_out,
)
from .sqrt import sqrt, sqrt_
from .square import square, square_, square_out
from .stack import stack
from .stage_deepseek_v4_mega_moe_inputs import stage_deepseek_v4_mega_moe_inputs
from .std import std
from .sub import sub, sub_
from .sum import sum, sum_dim, sum_dim_out, sum_out
from .sum_to_size import sum_to_size
from .swiglu import swiglu
from .t_copy import t_copy, t_copy_out
from .tan import tan, tan_
from .tanh import tanh, tanh_, tanh_backward
from .te_rmsnorm import te_rmsnorm_bwd, te_rmsnorm_fwd
from .threshold import threshold, threshold_backward
from .tile import tile
from .to import to_copy
from .topk import topk
from .trace import trace
from .trace_backward import trace_backward
from .trapezoid import trapezoid_x
from .trapz import trapz
from .tril import tril, tril_, tril_out
from .triu import triu, triu_
from .trunc_ import trunc, trunc_, trunc_out
from .unfold_backward import unfold_backward
from .uniform import uniform_
from .unique import _unique2
from .unique_consecutive import unique_consecutive
from .unsafe_index import unsafe_index
from .unsafe_index_put import unsafe_index_put, unsafe_index_put_impl
from .upsample_bicubic2d import upsample_bicubic2d
from .upsample_bicubic2d_aa import _upsample_bicubic2d_aa
from .upsample_bicubic2d_aa_backward import _upsample_bicubic2d_aa_backward
from .upsample_linear1d import upsample_linear1d
from .upsample_nearest1d import upsample_nearest1d
from .upsample_nearest2d import upsample_nearest2d
from .upsample_nearest3d import upsample_nearest3d
from .vander import vander
from .var import var, var_correction, var_dim
from .var_mean import var_mean
from .vdot import vdot
from .vector_norm import vector_norm
from .vstack import vstack
from .w8a8_block_fp8_matmul import w8a8_block_fp8_matmul
from .weight_norm import weight_norm
from .weightnorm import (
    weight_norm_interface,
    weight_norm_interface_backward,
)
from .where import (
    where_scalar_other,
    where_scalar_self,
    where_self,
    where_self_out,
)
from .zero import zero, zero_out
from .zeros import zero_, zeros
from .zeros_like import zeros_like

from ._embedding_bag_dense_backward import _embedding_bag_dense_backward
from ._embedding_bag_per_sample_weights_backward import (
    _embedding_bag_per_sample_weights_backward,
)
from ._embedding_bag_sparse_backward import _embedding_bag_sparse_backward
from ._gather_sparse_backward import _gather_sparse_backward
from ._upsample_bilinear2d_aa import _upsample_bilinear2d_aa
from ._upsample_bilinear2d_aa_backward import _upsample_bilinear2d_aa_backward
from ._upsample_lanczos2d_aa_backward import (
    upsample_lanczos2d_aa_backward,
    upsample_lanczos2d_aa_backward_grad_input,
)
from ._upsample_nearest_exact1d_backward import (
    _upsample_nearest_exact1d_backward,
    _upsample_nearest_exact1d_backward_grad_input,
)
from ._upsample_nearest_exact2d import _upsample_nearest_exact2d
from ._upsample_nearest_exact2d_backward import _upsample_nearest_exact2d_backward
from ._upsample_nearest_exact3d import _upsample_nearest_exact3d
from ._upsample_nearest_exact3d_backward import (
    _upsample_nearest_exact3d_backward,
    _upsample_nearest_exact3d_backward_grad_input,
)
from .affine_grid_generator_backward import affine_grid_generator_backward
from .as_strided_scatter import as_strided_scatter
from .batch_norm_gather_stats import batch_norm_gather_stats
from .batch_norm_gather_stats_with_counts import batch_norm_gather_stats_with_counts
from .cosine_embedding_loss import cosine_embedding_loss
from .cudnn_affine_grid_generator_backward import (
    cudnn_affine_grid_generator_backward,
    cudnn_affine_grid_generator_backward_out,
)
from .cudnn_grid_sampler import cudnn_grid_sampler, cudnn_grid_sampler_out
from .cudnn_grid_sampler_backward import (
    cudnn_grid_sampler_backward,
    cudnn_grid_sampler_backward_out,
)
from .diagonal_scatter import diagonal_scatter
from .embedding_bag import _embedding_bag, _embedding_bag_forward_only, embedding_bag
from .embedding_bag_backward import _embedding_bag_backward
from .embedding_renorm_ import embedding_renorm_
from .embedding_sparse_backward import embedding_sparse_backward
from .embedding_spmdm import embedding_spmdm
from .embedding_spmdm_grad import embedding_spmdm_grad
from .gather_block_quantized import gather_block_quantized
from .grid_sampler import grid_sampler
from .grid_sampler_2d import grid_sampler_2d
from .grid_sampler_3d import grid_sampler_3d
from .grid_sampler_3d_backward import grid_sampler_3d_backward
from .hinge_embedding_loss import hinge_embedding_loss
from .index_fill import index_fill, index_fill_
from .index_reduce import index_reduce, index_reduce_, index_reduce_out
from .index_select_backward import index_select_backward
from .masked_scatter_backward import masked_scatter_backward
from .put import put, put_out
from .put_ import put_
from .take import take, take_out
from .take_along_dim import take_along_dim, take_along_dim_out
from .upsample_bicubic2d_backward import (
    upsample_bicubic2d_backward,
    upsample_bicubic2d_backward_grad_input,
)
from .upsample_bilinear2d import upsample_bilinear2d
from .upsample_bilinear2d_backward import (
    upsample_bilinear2d_backward,
    upsample_bilinear2d_backward_grad_input,
)
from .upsample_lanczos2d_aa import (
    _upsample_lanczos2d_aa,
    _upsample_lanczos2d_aa_out,
    _upsample_lanczos2d_aa_vec,
)
from .upsample_linear1d_backward import upsample_linear1d_backward
from .upsample_nearest1d_backward import (
    upsample_nearest1d_backward,
    upsample_nearest1d_backward_grad_input,
)
from .upsample_nearest2d_backward import (
    upsample_nearest2d_backward,
    upsample_nearest2d_backward_grad_input,
)
from .upsample_nearest3d_backward import (
    upsample_nearest3d_backward,
    upsample_nearest3d_backward_grad_input,
)
from .upsample_trilinear3d import upsample_trilinear3d
from .upsample_trilinear3d_backward import upsample_trilinear3d_backward

from .cholesky import cholesky
from .cholesky_inverse import cholesky_inverse
from .cholesky_solve import cholesky_solve
from .detach_copy import detach_copy
from .geqrf import geqrf
from .inverse import inverse
from .ldl_factor_ex import ldl_factor_ex
from .linalg__powsum import linalg__powsum
from .linalg_cholesky import linalg_cholesky
from .linalg_cholesky_ex import linalg_cholesky_ex
from .linalg_cond import linalg_cond
from .linalg_cross import linalg_cross
from .linalg_det import linalg_det
from .linalg_eig import linalg_eig
from .linalg_eigh import linalg_eigh
from .linalg_eigvalsh import linalg_eigvalsh
from .linalg_householder_product import linalg_householder_product
from .linalg_inv import linalg_inv
from .linalg_inv_ex import linalg_inv_ex
from .linalg_ldl_factor import linalg_ldl_factor
from .linalg_ldl_solve import linalg_ldl_solve
from .linalg_lstsq import linalg_lstsq
from .linalg_lu import linalg_lu
from .linalg_lu_factor import linalg_lu_factor
from .linalg_lu_factor_ex import linalg_lu_factor_ex
from .linalg_lu_solve import linalg_lu_solve
from .linalg_matrix_exp import linalg_matrix_exp
from .linalg_matrix_norm import linalg_matrix_norm
from .linalg_matrix_power import linalg_matrix_power
from .linalg_matrix_rank import linalg_matrix_rank
from .linalg_matrix_sqrth import linalg_matrix_sqrth
from .linalg_pinv import linalg_pinv
from .linalg_polar import linalg_polar
from .linalg_qr import linalg_qr
from .linalg_slogdet import linalg_slogdet
from .linalg_solve import linalg_solve
from .linalg_solve_ex import linalg_solve_ex
from .linalg_solve_triangular import linalg_solve_triangular
from .linalg_tensorinv import linalg_tensorinv
from .linalg_tensorsolve import linalg_tensorsolve
from .linalg_vander import linalg_vander
from .logdet import logdet
from .lu_unpack import lu_unpack
from .matrix_exp_backward import matrix_exp_backward
from .matrix_power import matrix_power
from .orgqr import orgqr
from .ormqr import ormqr
from .pinverse import pinverse
from .slogdet import slogdet
from .triangular_indices import triangular_indices
from .triangular_solve import triangular_solve
from ._cholesky_solve_helper import _cholesky_solve_helper
from ._dyn_quant_pack_4bit_weight import _dyn_quant_pack_4bit_weight
from ._linalg_det import _linalg_det
from ._linalg_slogdet import _linalg_slogdet
from ._linalg_solve_ex import _linalg_solve_ex
from ._lu_with_info import _lu_with_info
from ._saturate_weight_to_fp16 import _saturate_weight_to_fp16
from ._spsolve import _spsolve

from .argsort import argsort
from .binomial import binomial
from .bucketize import bucketize
from .cauchy import cauchy
from .fft_ifftshift import fft_ifftshift
from .fft_irfftn import fft_irfftn
from .fft_rfft import fft_rfft
from .geometric import geometric
from .gru import gru
from .gru_cell import gru_cell
from .is_nonzero import is_nonzero
from .istft import istft
from .log_normal import log_normal
from .log_normal_ import log_normal_
from .lstm import lstm
from .lstm_cell import lstm_cell
from .mkldnn_rnn_layer import mkldnn_rnn_layer
from .msort import msort
from .nonzero_static import nonzero_static
from .normal_functional import normal_functional
from .quantized_gru import quantized_gru
from .quantized_lstm import quantized_lstm
from .randint import randint
from .randint_like import randint_like
from .rnn_relu import rnn_relu
from .rnn_relu_cell import rnn_relu_cell
from .rnn_tanh import rnn_tanh
from .rnn_tanh_cell import rnn_tanh_cell
from .searchsorted import searchsorted
from .unique_dim import unique_dim
from .unique_dim_consecutive import unique_dim_consecutive
from ._dirichlet_grad import _dirichlet_grad
from ._native_multi_head_attention import _native_multi_head_attention
from ._philox_uniform_ import _philox_uniform_
from ._sample_dirichlet import _sample_dirichlet
from ._scaled_dot_product_attention_math import _scaled_dot_product_attention_math
from ._sobol_engine_ff_ import _sobol_engine_ff_
from ._sobol_engine_initialize_state_ import _sobol_engine_initialize_state_
from ._sobol_engine_scramble_ import _sobol_engine_scramble_
from ._thnn_differentiable_gru_cell_backward import (
    _thnn_differentiable_gru_cell_backward,
)
from ._thnn_fused_gru_cell import _thnn_fused_gru_cell
from ._thnn_fused_lstm_cell import _thnn_fused_lstm_cell
from ._thnn_fused_lstm_cell_backward import _thnn_fused_lstm_cell_backward
from .cross_attention import cross_attention
from .cudnn_attention_backward import cudnn_attention_backward
from .flash_attention_backward import flash_attention_backward
from .thnn_differentiable_lstm_cell_backward import (
    thnn_differentiable_lstm_cell_backward,
)
from .thnn_fused_gru_cell_backward import thnn_fused_gru_cell_backward
from .topk_w8a16_fp8 import topk_w8a16_fp8
from .underscore_sobol_engine_draw import underscore_sobol_engine_draw

from ._adaptive_avg_pool2d_backward import _adaptive_avg_pool2d_backward
from ._adaptive_avg_pool3d import (
    _adaptive_avg_pool3d,
    _adaptive_avg_pool3d_out as adaptive_avg_pool3d_out,
    adaptive_avg_pool3d,
)
from ._convert_weight_to_int4pack import _convert_weight_to_int4pack
from ._convolution_double_backward import _convolution_double_backward
from ._slow_conv2d_backward import _slow_conv2d_backward
from ._slow_conv2d_forward import _slow_conv2d_forward
from .adaptive_avg_pool2d import (
    _adaptive_avg_pool2d_out as adaptive_avg_pool2d_out,
    adaptive_avg_pool2d,
)
from .adaptive_avg_pool3d_backward import (
    _adaptive_avg_pool3d_backward,
    adaptive_avg_pool3d_backward_grad_input,
)
from .adaptive_max_pool2d import adaptive_max_pool2d
from .adaptive_max_pool2d_backward import adaptive_max_pool2d_backward
from .adaptive_max_pool3d import adaptive_max_pool3d
from .adaptive_max_pool3d_backward import adaptive_max_pool3d_backward
from .conv_depthwise3d import conv_depthwise3d
from .conv_tbc import conv_tbc, conv_tbc_out
from .conv_tbc_backward import conv_tbc_backward
from .conv_transpose3d import conv_transpose3d
from .convert_indices_from_coo_to_csr import (
    _convert_indices_from_coo_to_csr,
    _convert_indices_from_coo_to_csr_out,
)
from .convert_indices_from_csr_to_coo import (
    _convert_indices_from_csr_to_coo,
    _convert_indices_from_csr_to_coo_out,
)
from .convolution import convolution
from .convolution_backward import convolution_backward, convolution_backward_out
from .convolution_backward_overrideable import (
    convolution_backward_overrideable,
    convolution_backward_overrideable_out,
)
from .convolution_overrideable import (
    convolution_overrideable,
    convolution_overrideable_out,
)
from .cudnn_convolution_transpose import cudnn_convolution_transpose
from .fractional_max_pool2d import fractional_max_pool2d, fractional_max_pool2d_backward
from .fractional_max_pool3d import fractional_max_pool3d
from .fractional_max_pool3d_backward import fractional_max_pool3d_backward
from .im2col import im2col
from .max_pool1d import max_pool1d
from .max_pool1d_with_indices import max_pool1d_with_indices
from .max_pool3d_with_indices_backward import max_pool3d_with_indices_backward
from .max_unpool2d import max_unpool2d
from .max_unpool3d import max_unpool3d
from .mkldnn_reorder_conv2d_weight import (
    mkldnn_reorder_conv2d_weight,
    mkldnn_reorder_conv2d_weight_out,
)
from .quantized_max_pool1d import quantized_max_pool1d, quantized_max_pool1d_out
from .quantized_max_pool2d import quantized_max_pool2d, quantized_max_pool2d_out
from .quantized_max_pool3d import quantized_max_pool3d, quantized_max_pool3d_out
from .slow_conv_dilated2d import slow_conv_dilated2d, slow_conv_dilated2d_out
from .slow_conv_dilated3d import slow_conv_dilated3d, slow_conv_dilated3d_out
from .slow_conv_transpose2d import slow_conv_transpose2d
from .slow_conv_transpose3d import slow_conv_transpose3d
from .thnn_conv2d import thnn_conv2d

from .ccol_indices_copy import ccol_indices_copy
from .coalesce import coalesce
from .col_indices import col_indices
from .col_indices_copy import col_indices_copy
from .copy_sparse_to_sparse_ import copy_sparse_to_sparse_
from .crow_indices import crow_indices
from .crow_indices_copy import crow_indices_copy
from .indices_copy import indices_copy
from .nested_to_padded_tensor import nested_to_padded_tensor
from .row_indices_copy import row_indices_copy
from .scaled_grouped_mm import scaled_grouped_mm
from .scaled_mm import scaled_mm, scaled_mm_out
from .scatter_reduce import scatter_reduce
from .smm import smm
from .sparse_compressed_tensor import sparse_compressed_tensor
from .sparse_coo_tensor import sparse_coo_tensor
from .sparse_csc_tensor import sparse_csc_tensor
from .sparse_csr_tensor import sparse_csr_tensor
from .sparse_mask import sparse_mask
from .sparse_resize_ import sparse_resize_
from .sparse_sampled_addmm import sparse_sampled_addmm, sparse_sampled_addmm_out
from .spdiags import spdiags
from .split_copy import split_copy
from .split_with_sizes_copy import split_with_sizes_copy
from .squeeze_copy import squeeze_copy
from .to_dense_backward import to_dense_backward
from .unfold_copy import unfold_copy
from .values_copy import values_copy
from ._coalesced_ import _coalesced_
from ._indices_copy import _indices_copy
from ._jagged_to_padded_dense_forward import _jagged_to_padded_dense_forward
from ._nested_from_padded import _nested_from_padded
from ._nested_from_padded_and_nested_example import (
    _nested_from_padded_and_nested_example,
)
from ._nested_from_padded_tensor import _nested_from_padded_tensor
from ._nested_select_backward import _nested_select_backward
from ._nested_tensor_from_mask import _nested_tensor_from_mask
from ._nested_tensor_from_mask_left_aligned import _nested_tensor_from_mask_left_aligned
from ._nested_tensor_softmax_with_shape import _nested_tensor_softmax_with_shape
from ._nested_view_from_jagged_copy import _nested_view_from_jagged_copy
from ._pack_padded_sequence import _pack_padded_sequence
from ._sparse_log_softmax import _sparse_log_softmax
from ._sparse_log_softmax_backward_data import _sparse_log_softmax_backward_data
from ._sparse_mask_projection import _sparse_mask_projection
from ._sparse_semi_structured_apply import _sparse_semi_structured_apply
from ._sparse_semi_structured_apply_dense import _sparse_semi_structured_apply_dense
from ._sparse_semi_structured_linear import _sparse_semi_structured_linear
from ._sparse_semi_structured_tile import _sparse_semi_structured_tile
from ._sparse_softmax import _sparse_softmax
from ._sparse_softmax_backward_data import _sparse_softmax_backward_data
from ._validate_sparse_coo_tensor_args import _validate_sparse_coo_tensor_args
from ._validate_sparse_csc_tensor_args import _validate_sparse_csc_tensor_args
from ._values_copy import _values_copy
from .padded_dense_to_jagged_forward import padded_dense_to_jagged_forward
from .sparse_broadcast_to import sparse_broadcast_to
from .sparse_bsc_tensor_unsafe import sparse_bsc_tensor_unsafe
from .sparse_bsr_tensor_unsafe import sparse_bsr_tensor_unsafe
from .sparse_csc_tensor_unsafe import sparse_csc_tensor_unsafe
from .to_sparse_semi_structured import to_sparse_semi_structured
from .acosh import acosh, acosh_out
from .acosh_ import acosh_
from .amin import amin
from .arccos import arccos
from .arcsin import arcsin
from .arctanh import arctanh
from .argwhere import argwhere
from .asin import asin
from .atanh import atanh
from .atanh_ import atanh_
from .bartlett_window import bartlett_window
from .binary_cross_entropy import binary_cross_entropy
from .binary_cross_entropy_with_logits import binary_cross_entropy_with_logits
from .bitwise_xor import (
    bitwise_xor_scalar,
    bitwise_xor_scalar_,
    bitwise_xor_scalar_tensor,
    bitwise_xor_tensor,
    bitwise_xor_tensor_,
)
from .blackman_window import blackman_window
from .copysign_ import copysign_
from .deg2rad import deg2rad
from .fix_ import fix_
from .fmax import fmax, fmax_out
from .frac_ import frac_
from .frobenius_norm import frobenius_norm
from .gcd_ import gcd_
from .hamming_window import hamming_window
from .hardshrink import hardshrink, hardshrink_out
from .hardsigmoid_ import hardsigmoid_
from .hardswish import hardswish, hardswish_out
from .hardtanh import hardtanh, hardtanh_out
from .hardtanh_ import hardtanh_
from .heaviside import heaviside, heaviside_out
from .heaviside_ import heaviside_
from .huber_loss import huber_loss
from .kaiser_window import kaiser_window
from .kl_div import kl_div
from .l1_loss import l1_loss
from .lcm import lcm
from .log1p import log1p
from .log2 import log2
from .log_sigmoid_forward import log_sigmoid_forward
from .logaddexp2 import logaddexp2, logaddexp2_out
from .mish import mish
from .mish_ import mish_
from .nan_to_num_ import nan_to_num_
from .nanmean import nanmean
from .nansum import nansum
from .negative_ import negative_
from .nextafter import nextafter
from .nextafter_ import nextafter_
from .norm import norm
from .rad2deg import rad2deg
from .relu6_ import relu6_
from .sigmoid_ import sigmoid_
from .sign import sign
from .sinc import sinc
from .std_mean import std_mean

from .and_tensor import and_tensor
from .arccosh_ import arccosh_
from .cosine_similarity import cosine_similarity
from .float_power_ import (
    float_power_tensor_tensor,
    float_power_tensor_scalar,
    float_power_scalar_tensor,
    float_power_tensor_tensor_out,
    float_power_tensor_scalar_out,
    float_power_scalar_tensor_out,
)
from .fmod_ import fmod, fmod_
from .ldexp import ldexp, ldexp_out
from .ldexp_ import ldexp_
from .not_equal import not_equal, not_equal_scalar
from .or_tensor import or_tensor
from .sspaddmm import sspaddmm, sspaddmm_out
from .svd import svd
from .tensordot import tensordot, tensordot_out
from .transpose_copy import transpose_copy
from .trilinear import _trilinear, _trilinear_out
from .triplet_margin_loss import triplet_margin_loss
from .unbind_copy import unbind_copy
from .view_as_complex_copy import view_as_complex_copy
from .view_as_real_copy import view_as_real_copy
from .view_copy import view_copy
from .weight_int4pack_mm import weight_int4pack_mm
from .weight_int8pack_mm import weight_int8pack_mm
from .xlogy import (
    xlogy,
    xlogy_out,
    xlogy_tensor_scalar,
    xlogy_tensor_scalar_out,
    xlogy_scalar_tensor,
    xlogy_scalar_tensor_out,
)

__all__ = [
    "SUPPORTED_FP8_DTYPE",
    "ScaleDotProductAttention",
    "__ilshift__",
    "__irshift__",
    "__rshift__",
    "__rshift___out",
    "_add_relu",
    "_add_relu_",
    "_addmm_activation",
    "_aminmax",
    "_aminmax_out",
    "_amp_foreach_non_finite_check_and_unscale_",
    "_amp_update_scale_",
    "_assert_async",
    "_batch_norm_impl_index",
    "_batch_norm_impl_index_backward",
    "_batch_norm_no_update",
    "_batch_norm_with_update",
    "_batch_norm_with_update_functional",
    "_cdist_backward",
    "_cdist_forward",
    "_compute_linear_combination",
    "_compute_linear_combination_out",
    "_conj",
    "_conj_copy",
    "_conj_copy_out",
    "_conv_depthwise2d",
    "_cslt_sparse_mm",
    "_ctc_loss",
    "_ctc_loss_backward",
    "_cummin_helper",
    "_dim_arange",
    "_dyn_quant_matmul_4bit",
    "_euclidean_dist",
    "_fake_quantize_learnable_per_channel_affine",
    "_fake_quantize_learnable_per_channel_affine_backward",
    "_fake_quantize_learnable_per_tensor_affine",
    "_fake_quantize_learnable_per_tensor_affine_backward",
    "_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
    "_fill_mem_eff_dropout_mask_",
    "_foreach_abs",
    "_foreach_abs_",
    "_foreach_acos",
    "_foreach_acos_",
    "_foreach_asin",
    "_foreach_asin_",
    "_foreach_atan",
    "_foreach_atan_",
    "_foreach_ceil",
    "_foreach_ceil_",
    "_foreach_copy",
    "_foreach_copy_",
    "_foreach_cos",
    "_foreach_cos_",
    "_foreach_cosh",
    "_foreach_cosh_",
    "_foreach_erf",
    "_foreach_erf_",
    "_foreach_erfc",
    "_foreach_erfc_",
    "_foreach_exp",
    "_foreach_exp_",
    "_foreach_expm1",
    "_foreach_expm1_",
    "_foreach_floor",
    "_foreach_floor_",
    "_foreach_frac",
    "_foreach_frac_",
    "_foreach_lgamma",
    "_foreach_lgamma_",
    "_foreach_log",
    "_foreach_log10",
    "_foreach_log10_",
    "_foreach_log1p",
    "_foreach_log1p_",
    "_foreach_log2",
    "_foreach_log2_",
    "_foreach_log_",
    "_foreach_max",
    "_foreach_neg",
    "_foreach_neg_",
    "_foreach_norm",
    "_foreach_pow_ScalarAndTensor",
    "_foreach_reciprocal",
    "_foreach_reciprocal_",
    "_foreach_round",
    "_foreach_round_",
    "_foreach_rsqrt",
    "_foreach_rsqrt_",
    "_foreach_sigmoid",
    "_foreach_sigmoid_",
    "_foreach_sign",
    "_foreach_sign_",
    "_foreach_sin",
    "_foreach_sin_",
    "_foreach_sinh",
    "_foreach_sinh_",
    "_foreach_sqrt",
    "_foreach_sqrt_",
    "_foreach_tan",
    "_foreach_tan_",
    "_foreach_tanh",
    "_foreach_tanh_",
    "_foreach_trunc",
    "_foreach_trunc_",
    "_foreach_zero",
    "_foreach_zero_",
    "_functional_assert_async",
    "_functional_sym_constrain_range",
    "_functional_sym_constrain_range_for_size",
    "_fused_adagrad_",
    "_fused_adam",
    "_fused_adam_",
    "_fused_adamw",
    "_fused_adamw_",
    "_fused_dropout",
    "_fused_moving_avg_obs_fq_helper",
    "_fused_rms_norm",
    "_fused_rms_norm_backward",
    "_fused_rms_norm_forward",
    "_fused_sgd_",
    "_fw_primal_copy",
    "_fw_primal_copy_out",
    "_histogramdd_from_bin_cts",
    "_histogramdd_from_bin_cts_out",
    "_histogramdd_from_bin_tensors",
    "_histogramdd_from_bin_tensors_out",
    "_index_put_impl_",
    "_is_all_true",
    "_is_any_true",
    "_list_to_tensor",
    "_logcumsumexp",
    "_logcumsumexp_out",
    "_make_dual_copy",
    "_make_dual_copy_out",
    "_make_per_channel_quantized_tensor",
    "_make_per_tensor_quantized_tensor",
    "_make_per_tensor_quantized_tensor_out",
    "_masked_scale",
    "_masked_softmax",
    "_masked_softmax_backward",
    "_native_batch_norm_legit_functional",
    "_native_batch_norm_legit_no_training",
    "_neg_view_copy",
    "_neg_view_copy_out",
    "_nested_sum_backward",
    "_new_zeros_with_same_feature_meta",
    "_pad_circular",
    "_pad_enum",
    "_pad_packed_sequence",
    "_pdist_backward",
    "_pdist_forward",
    "_philox_normal_",
    "_prelu_kernel",
    "_prelu_kernel_backward",
    "_reshape_alias_copy",
    "_reshape_copy",
    "_reshape_from_tensor",
    "_resize_output",
    "_resize_output_",
    "_rowwise_prune",
    "_safe_softmax",
    "_scaled_grouped_mm_v2",
    "_scaled_mm_v2",
    "_segment_reduce_backward",
    "_segment_reduce_backward_out",
    "_sparse_addmm",
    "_sparse_mm",
    "_sparse_mm_reduce_impl",
    "_sparse_mm_reduce_impl_backward",
    "_sparse_semi_structured_addmm",
    "_sparse_semi_structured_mm",
    "_sparse_sparse_matmul",
    "_sparse_sparse_matmul_out",
    "_sparse_sum",
    "_sparse_sum_backward",
    "_sparse_sum_backward_out",
    "_sparse_sum_dim",
    "_sparse_sum_dim_dtype",
    "_sparse_sum_dim_out",
    "_sparse_sum_dtype",
    "_stack",
    "_transform_bias_rescale_qkv",
    "_trilinear",
    "_trilinear_out",
    "_unique2",
    "_unsafe_masked_index",
    "_unsafe_masked_index_put_accumulate",
    "_upsample_bicubic2d_aa",
    "_upsample_bicubic2d_aa_backward",
    "_upsample_nearest_exact1d",
    "_validate_sparse_bsc_tensor_args",
    "_validate_sparse_compressed_tensor_args",
    "_weight_int4pack_mm_with_scales_and_zeros",
    "_weight_norm",
    "_wrapped_linear_prepack",
    "_wrapped_quantized_linear_prepacked",
    "abs",
    "abs_",
    "absolute",
    "acos",
    "act_quant_triton",
    "add",
    "add_",
    "add_rms_norm",
    "addbmm",
    "addbmm_",
    "addcdiv",
    "addcdiv_out",
    "addcmul",
    "addcmul_out",
    "addmm",
    "addmm_dtype",
    "addmm_dtype_out",
    "addmm_out",
    "addmv",
    "addmv_out",
    "addr",
    "affine_grid_generator",
    "alias",
    "alias_backward",
    "alias_copy",
    "alias_copy_out",
    "all",
    "all_dim",
    "all_dims",
    "allclose",
    "alpha_dropout",
    "alpha_dropout_",
    "amax",
    "aminmax",
    "and_tensor",
    "angle",
    "any",
    "any_dim",
    "any_dims",
    "arange",
    "arange_start",
    "arccosh",
    "arccosh_",
    "arccosh_out",
    "arcsinh",
    "arcsinh_",
    "arcsinh_out",
    "arctan2",
    "arctan2_",
    "arctan2_out",
    "arctan_",
    "arctanh_",
    "argmax",
    "argmin",
    "as_strided_copy",
    "as_strided_copy_out",
    "asinh",
    "asinh_",
    "asinh_out",
    "atan",
    "atan2",
    "atan2_out",
    "atan_",
    "atleast_1d",
    "atleast_3d",
    "avg_pool2d",
    "avg_pool2d_backward",
    "avg_pool3d",
    "avg_pool3d_backward",
    "baddbmm",
    "baddbmm_out",
    "batch_norm",
    "batch_norm_backward",
    "batch_norm_backward_elemt",
    "batch_norm_backward_reduce",
    "batch_norm_elemt",
    "batch_norm_stats",
    "batch_norm_update_stats",
    "beam_search_score",
    "beam_search_score_",
    "bernoulli_",
    "bf16_paged_mqa_logits",
    "bilinear",
    "binary_cross_entropy_backward",
    "bincount",
    "bitwise_and_scalar",
    "bitwise_and_scalar_",
    "bitwise_and_scalar_tensor",
    "bitwise_and_tensor",
    "bitwise_and_tensor_",
    "bitwise_left_shift",
    "bitwise_not",
    "bitwise_not_",
    "bitwise_or_scalar",
    "bitwise_or_scalar_",
    "bitwise_or_scalar_tensor",
    "bitwise_or_tensor",
    "bitwise_or_tensor_",
    "bitwise_right_shift",
    "block_diag",
    "bmm",
    "bmm_out",
    "bmm_w8a8",
    "bmm_w8a8_fp8",
    "c_acos",
    "c_asin",
    "c_atan",
    "c_cos",
    "c_cosh",
    "c_div",
    "c_exp",
    "c_expm1",
    "c_log",
    "c_log10",
    "c_log1p",
    "c_log2",
    "c_mul",
    "c_neg",
    "c_reciprocal",
    "c_rsqrt",
    "c_sigmoid",
    "c_sin",
    "c_sinh",
    "c_sqrt",
    "c_tan",
    "c_tanh",
    "cartesian_prod",
    "cast_Byte",
    "cast_Char",
    "cast_Double",
    "cast_Float",
    "cast_Half",
    "cast_Int",
    "cast_Long",
    "cast_Short",
    "cat",
    "cat_out",
    "cdist",
    "ceil",
    "ceil_",
    "ceil_out",
    "celu",
    "celu_",
    "chain_matmul",
    "chain_matmul_out",
    "chalf",
    "channel_shuffle",
    "choose_qparams_optimized",
    "chunk_cat",
    "clamp",
    "clamp_",
    "clamp_max",
    "clamp_max_",
    "clamp_max_out",
    "clamp_min",
    "clamp_min_",
    "clamp_tensor",
    "clamp_tensor_",
    "clip",
    "clip_",
    "clone",
    "col2im",
    "column_stack",
    "column_stack_out",
    "combinations",
    "concat_and_cache_mla",
    "concatenate",
    "conj_physical",
    "constant_pad_nd",
    "contiguous",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "convolution_overrideable_backward",
    "copy",
    "copy_",
    "copysign",
    "copysign_out",
    "corrcoef",
    "cos",
    "cos_",
    "cosh",
    "cosh_",
    "cosh_out",
    "cosine_similarity",
    "count_nonzero",
    "cov",
    "ctc_loss",
    "cudnn_batch_norm_backward",
    "cudnn_convolution",
    "cudnn_convolution_add_relu",
    "cudnn_convolution_relu",
    "cudnn_ctc_loss",
    "cummax",
    "cummin",
    "cumprod",
    "cumprod_",
    "cumsum",
    "cumsum_backward",
    "cumsum_out",
    "cumulative_trapezoid",
    "deg2rad_backward",
    "dequantize",
    "dgeglu",
    "diag",
    "diag_embed",
    "diag_embed_backward",
    "diagflat",
    "diagonal_backward",
    "diagonal_copy",
    "diagonal_scatter_backward",
    "diff",
    "digamma_",
    "dist",
    "div_mode",
    "div_mode_",
    "dot",
    "dreglu",
    "dropout",
    "dropout_",
    "dropout_backward",
    "dstack",
    "dswiglu",
    "elu",
    "elu_",
    "elu_backward",
    "embedding",
    "embedding_backward",
    "embedding_dense_backward",
    "empty",
    "empty_permuted",
    "eq",
    "eq_scalar",
    "equal",
    "erf",
    "erf_",
    "erfinv",
    "erfinv_",
    "erfinv_out",
    "exp",
    "exp2",
    "exp2_",
    "exp_",
    "exp_out",
    "expm1",
    "expm1_",
    "expm1_out",
    "exponential_",
    "eye",
    "eye_m",
    "fake_quantize_per_channel_affine",
    "fake_quantize_per_channel_affine_cachemask",
    "fake_quantize_per_channel_affine_cachemask_backward",
    "fake_quantize_per_channel_affine_cachemask_out",
    "fake_quantize_per_tensor_affine",
    "fake_quantize_per_tensor_affine_cachemask",
    "fake_quantize_per_tensor_affine_cachemask_backward",
    "fake_quantize_per_tensor_affine_cachemask_out",
    "feature_alpha_dropout",
    "feature_alpha_dropout_",
    "feature_dropout",
    "feature_dropout_",
    "fft",
    "fill_diagonal_",
    "fill_scalar",
    "fill_scalar_",
    "fill_scalar_out",
    "fill_tensor",
    "fill_tensor_",
    "fill_tensor_out",
    "flash_attention_forward",
    "flash_attn_varlen_func",
    "flash_attn_varlen_opt_func",
    "flatten_dense_tensors",
    "flip",
    "fliplr",
    "flipud",
    "float_power_scalar_tensor",
    "float_power_scalar_tensor_out",
    "float_power_tensor_scalar",
    "float_power_tensor_scalar_out",
    "float_power_tensor_tensor",
    "float_power_tensor_tensor_out",
    "floor_",
    "floor_divide",
    "floor_divide_",
    "fmin",
    "fmin_out",
    "fmod",
    "fmod_",
    "fmod_scalar",
    "fmod_scalar_",
    "fmod_tensor",
    "fmod_tensor_",
    "fp8_matmul",
    "fp8_mqa_logits",
    "fp8_paged_mqa_logits",
    "frexp",
    "full",
    "full_like",
    "fused_deepseek_v4_qnorm_rope_kv_rope_insert",
    "fused_moving_avg_obs_fake_quant",
    "gather",
    "gather_backward",
    "gcd",
    "gcd_out",
    "ge",
    "ge_scalar",
    "geglu",
    "gelu",
    "gelu_",
    "gelu_and_mul",
    "gelu_backward",
    "gemma_rms_norm",
    "ger",
    "get_paged_mqa_logits_metadata",
    "get_scheduler_metadata",
    "glu",
    "glu_backward",
    "glu_backward_jvp",
    "glu_jvp",
    "greater",
    "greater_out",
    "greater_scalar",
    "greater_scalar_out",
    "grid_sample",
    "group_mm",
    "group_norm",
    "group_norm_backward",
    "grouped_gemm_w8a8",
    "gt",
    "gt_scalar",
    "hadamard_transform",
    "hardshrink_backward",
    "hardsigmoid",
    "hardsigmoid_backward",
    "hardsigmoid_out",
    "hardswish_",
    "hardswish_backward",
    "hardtanh_backward",
    "hash_tensor",
    "histc",
    "histogram",
    "histogram_bin_ct",
    "histogram_bins_tensor",
    "histogramdd",
    "hspmm",
    "hstack",
    "hypot",
    "hypot_out",
    "i0",
    "i0_",
    "i0_out",
    "igamma",
    "igamma_",
    "igammac",
    "igammac_",
    "igammac_out",
    "index",
    "index_add",
    "index_add_",
    "index_copy",
    "index_put",
    "index_put_",
    "index_select",
    "infinitely_differentiable_gelu_backward",
    "inner",
    "instance_norm",
    "int_mm",
    "int_mm_out",
    "int_repr",
    "is_same_size",
    "isclose",
    "isfinite",
    "isin",
    "isinf",
    "isnan",
    "isneginf",
    "isneginf_out",
    "isposinf",
    "isposinf_out",
    "isreal",
    "kron",
    "layer_norm",
    "layer_norm_backward",
    "ldexp",
    "ldexp_",
    "ldexp_out",
    "le",
    "le_scalar",
    "leaky_relu",
    "leaky_relu_",
    "leaky_relu_out",
    "lerp_scalar",
    "lerp_scalar_",
    "lerp_tensor",
    "lerp_tensor_",
    "less_equal",
    "less_equal_",
    "less_equal_scalar",
    "less_equal_scalar_",
    "lgamma",
    "lgamma_",
    "lift_fresh",
    "lift_fresh_copy",
    "lift_fresh_copy_out",
    "linalg_multi_dot",
    "linalg_multi_dot_out",
    "linalg_norm",
    "linalg_vecdot",
    "linalg_vecdot_out",
    "linear",
    "linspace",
    "log",
    "log1p_",
    "log10",
    "log10_",
    "log10_out",
    "log_sigmoid",
    "log_sigmoid_backward",
    "log_softmax",
    "log_softmax_backward",
    "log_softmax_backward_out",
    "log_softmax_out",
    "logaddexp",
    "logaddexp_out",
    "logcumsumexp",
    "logcumsumexp_out",
    "logical_and",
    "logical_and_",
    "logical_not",
    "logical_or",
    "logical_or_",
    "logical_xor",
    "logit",
    "logit_",
    "logit_backward",
    "logit_out",
    "logspace",
    "logsumexp",
    "lt",
    "lt_scalar",
    "mT",
    "margin_ranking_loss",
    "masked_fill",
    "masked_fill_",
    "masked_scatter",
    "masked_scatter_",
    "masked_select",
    "masked_select_backward",
    "matmul_bias_activation",
    "matmuladd",
    "matrix_H",
    "max",
    "max_dim",
    "max_pool2d_backward",
    "max_pool2d_with_indices",
    "max_pool3d_backward",
    "max_pool3d_with_indices",
    "maximum",
    "mean",
    "mean_dim",
    "median",
    "median_dim",
    "mha_fwd",
    "min",
    "min_dim",
    "minimum",
    "mish_backward",
    "mixed_dtypes_linear",
    "mm",
    "mm_out",
    "mm_streamk",
    "mode",
    "mse_loss",
    "mse_loss_backward",
    "mul",
    "mul_",
    "multi_margin_loss",
    "multilabel_margin_loss",
    "multilabel_margin_loss_backward",
    "multilabel_margin_loss_forward",
    "multinomial",
    "mv",
    "mvlgamma",
    "mvlgamma_",
    "nan_to_num",
    "nanmedian",
    "nanmedian_dim",
    "nanmedian_dim_values",
    "nanmedian_out",
    "nanquantile",
    "nanquantile_out",
    "nanquantile_scalar",
    "nanquantile_scalar_out",
    "narrow_copy",
    "native_channel_shuffle",
    "native_group_norm",
    "native_norm",
    "ne",
    "ne_scalar",
    "neg",
    "neg_",
    "new_full",
    "new_ones",
    "new_zeros",
    "new_zeros_out",
    "nll_loss2d",
    "nll_loss2d_backward",
    "nll_loss2d_forward",
    "nll_loss_backward",
    "nll_loss_forward",
    "nll_loss_nd_backward",
    "nll_loss_nd_forward",
    "nonzero",
    "nonzero_numpy",
    "norm_except_dim",
    "normal_",
    "normal_float_tensor",
    "normal_tensor_float",
    "normal_tensor_tensor",
    "normed_cumsum",
    "not_equal",
    "not_equal_scalar",
    "numpy_T",
    "one_hot",
    "ones",
    "ones_like",
    "or_tensor",
    "outer",
    "pad",
    "pad_sequence",
    "pairwise_distance",
    "pdist",
    "per_token_group_quant_fp8",
    "permute_copy",
    "pixel_shuffle",
    "pixel_unshuffle",
    "pixel_unshuffle_out",
    "poisson_nll_loss",
    "polar",
    "polygamma",
    "polygamma_",
    "polygamma_out",
    "pow_scalar",
    "pow_tensor_scalar",
    "pow_tensor_scalar_",
    "pow_tensor_tensor",
    "pow_tensor_tensor_",
    "prelu",
    "prod",
    "prod_dim",
    "quantile",
    "quantized_batch_norm",
    "quantized_batch_norm_out",
    "rand",
    "rand_like",
    "randn",
    "randn_like",
    "randperm",
    "range",
    "reciprocal",
    "reciprocal_",
    "reflection_pad1d",
    "reflection_pad1d_out",
    "reflection_pad2d",
    "reflection_pad2d_out",
    "reflection_pad3d_backward",
    "registered_wrappers",
    "reglu",
    "relu",
    "relu6",
    "relu_",
    "remainder",
    "remainder_",
    "renorm",
    "renorm_",
    "repeat",
    "repeat_interleave_self_int",
    "repeat_interleave_self_tensor",
    "repeat_interleave_tensor",
    "replication_pad1d",
    "replication_pad1d_backward",
    "replication_pad1d_out",
    "replication_pad2d_backward",
    "replication_pad2d_backward_grad_input",
    "replication_pad3d",
    "reshape_and_cache_flash",
    "resolve_conj",
    "resolve_neg",
    "rms_norm",
    "rms_norm_backward",
    "rms_norm_forward",
    "rms_norm_w8a16_fp8",
    "roll",
    "rot90",
    "round",
    "round_",
    "round_out",
    "row_stack_out",
    "rrelu",
    "rrelu_",
    "rrelu_with_noise",
    "rrelu_with_noise_backward",
    "rrelu_with_noise_functional",
    "rsqrt",
    "rsqrt_",
    "rsub_scalar",
    "rsub_tensor",
    "rwkv_ka_fusion",
    "rwkv_mm_sparsity",
    "scalar_tensor",
    "scaled_dot_product_attention",
    "scaled_dot_product_attention_backward",
    "scaled_dot_product_attention_forward",
    "scaled_softmax_backward",
    "scaled_softmax_forward",
    "scatter",
    "scatter_",
    "scatter_add_",
    "scatter_reduce_",
    "segment_reduce",
    "segment_reduce_out",
    "select_backward",
    "select_copy",
    "select_scatter",
    "selu",
    "selu_",
    "sgn_",
    "sigmoid",
    "sigmoid_",
    "sigmoid_backward",
    "signbit",
    "signbit_out",
    "silu",
    "silu_",
    "silu_backward",
    "sin",
    "sin_",
    "sinh_",
    "slice_backward",
    "slice_copy",
    "slice_copy_out",
    "slice_scatter",
    "smooth_l1_loss",
    "smooth_l1_loss_backward",
    "smooth_l1_loss_out",
    "soft_margin_loss",
    "soft_margin_loss_backward",
    "soft_margin_loss_out",
    "softmax",
    "softmax_backward",
    "softmax_backward_out",
    "softmax_out",
    "softplus",
    "softshrink",
    "softshrink_backward",
    "softshrink_out",
    "sort",
    "sort_stable",
    "sparse_coo_tensor_unsafe",
    "sparse_coo_tensor_with_dims_and_tensors",
    "sparse_csr_prod",
    "sparse_csr_sum",
    "sparse_csr_sum_out",
    "sparse_csr_tensor_unsafe",
    "sparse_resize_and_clear_",
    "spdiags",
    "special_airy_ai",
    "special_airy_ai_out",
    "special_bessel_j0",
    "special_bessel_j1",
    "special_bessel_y0",
    "special_bessel_y1",
    "special_chebyshev_polynomial_t",
    "special_chebyshev_polynomial_u",
    "special_chebyshev_polynomial_v",
    "special_chebyshev_polynomial_w",
    "special_entr",
    "special_erfc",
    "special_erfcx",
    "special_erfinv",
    "special_expit",
    "special_gammainc",
    "special_gammaln",
    "special_gammaln_out",
    "special_hermite_polynomial_h",
    "special_hermite_polynomial_he",
    "special_i0",
    "special_i0_out",
    "special_i0e",
    "special_i0e_out",
    "special_i1",
    "special_i1_out",
    "special_i1e",
    "special_laguerre_polynomial_l",
    "special_legendre_polynomial_p",
    "special_log1p",
    "special_log1p_out",
    "special_log_ndtr",
    "special_log_ndtr_",
    "special_log_softmax",
    "special_logit",
    "special_logit_out",
    "special_logsumexp",
    "special_modified_bessel_i0",
    "special_modified_bessel_i0_out",
    "special_modified_bessel_i1",
    "special_modified_bessel_i1_out",
    "special_modified_bessel_k1",
    "special_modified_bessel_k1_out",
    "special_ndtr",
    "special_ndtri",
    "special_psi",
    "special_psi_out",
    "special_round",
    "special_round_out",
    "special_shifted_chebyshev_polynomial_t",
    "special_shifted_chebyshev_polynomial_u",
    "special_shifted_chebyshev_polynomial_u_",
    "special_shifted_chebyshev_polynomial_v",
    "special_shifted_chebyshev_polynomial_w",
    "special_sinc",
    "special_spherical_bessel_j0",
    "special_xlog1py",
    "special_xlogy",
    "special_xlogy_",
    "special_zeta",
    "special_zeta_out",
    "special_zeta_scalar_tensor",
    "special_zeta_scalar_tensor_out",
    "special_zeta_tensor_scalar",
    "special_zeta_tensor_scalar_out",
    "split_copy",
    "split_with_sizes_copy",
    "sqrt",
    "sqrt_",
    "square",
    "square_",
    "square_out",
    "squeeze_copy",
    "stack",
    "stage_deepseek_v4_mega_moe_inputs",
    "std",
    "sub",
    "sub_",
    "sum",
    "sum_dim",
    "sum_dim_out",
    "sum_out",
    "sum_to_size",
    "swiglu",
    "t_copy",
    "t_copy_out",
    "tan",
    "tan_",
    "tanh",
    "tanh_",
    "tanh_backward",
    "te_rmsnorm_bwd",
    "te_rmsnorm_fwd",
    "threshold",
    "threshold_backward",
    "tile",
    "to_copy",
    "topk",
    "trace",
    "trace_backward",
    "trapezoid_x",
    "trapz",
    "tril",
    "tril_",
    "tril_out",
    "triplet_margin_loss",
    "triu",
    "triu_",
    "true_divide",
    "true_divide_",
    "true_divide_out",
    "trunc",
    "trunc_",
    "trunc_out",
    "unfold_backward",
    "uniform_",
    "unique_consecutive",
    "unsafe_index",
    "unsafe_index_put",
    "unsafe_index_put_impl",
    "upsample_bicubic2d",
    "upsample_linear1d",
    "upsample_nearest1d",
    "upsample_nearest2d",
    "upsample_nearest3d",
    "vander",
    "var",
    "var_correction",
    "var_dim",
    "var_mean",
    "vdot",
    "vector_norm",
    "vstack",
    "w8a8_block_fp8_matmul",
    "weight_norm",
    "weight_norm_differentiable_backward",
    "weight_norm_interface",
    "weight_norm_interface_backward",
    "where_scalar_other",
    "where_scalar_self",
    "where_self",
    "where_self_out",
    "xlogy",
    "xlogy_out",
    "xlogy_scalar_tensor",
    "xlogy_scalar_tensor_out",
    "xlogy_tensor_scalar",
    "xlogy_tensor_scalar_out",
    "xor",
    "xor_",
    "xor_scalar",
    "xor_scalar_",
    "xor_scalar_tensor",
    "zero",
    "zero_",
    "zero_out",
    "zeros",
    "zeros_like",
    "_embedding_bag",
    "_embedding_bag_backward",
    "_embedding_bag_dense_backward",
    "_embedding_bag_forward_only",
    "_embedding_bag_per_sample_weights_backward",
    "_embedding_bag_sparse_backward",
    "_gather_sparse_backward",
    "_upsample_bilinear2d_aa",
    "_upsample_bilinear2d_aa_backward",
    "_upsample_lanczos2d_aa",
    "_upsample_lanczos2d_aa_out",
    "_upsample_lanczos2d_aa_vec",
    "_upsample_nearest_exact1d_backward",
    "_upsample_nearest_exact1d_backward_grad_input",
    "_upsample_nearest_exact2d",
    "_upsample_nearest_exact2d_backward",
    "_upsample_nearest_exact3d",
    "_upsample_nearest_exact3d_backward",
    "_upsample_nearest_exact3d_backward_grad_input",
    "affine_grid_generator_backward",
    "as_strided_scatter",
    "batch_norm_gather_stats",
    "batch_norm_gather_stats_with_counts",
    "cosine_embedding_loss",
    "cudnn_affine_grid_generator_backward",
    "cudnn_affine_grid_generator_backward_out",
    "cudnn_grid_sampler",
    "cudnn_grid_sampler_backward",
    "cudnn_grid_sampler_backward_out",
    "cudnn_grid_sampler_out",
    "diagonal_scatter",
    "embedding_bag",
    "embedding_renorm_",
    "embedding_sparse_backward",
    "embedding_spmdm",
    "embedding_spmdm_grad",
    "gather_block_quantized",
    "grid_sampler",
    "grid_sampler_2d",
    "grid_sampler_3d",
    "grid_sampler_3d_backward",
    "hinge_embedding_loss",
    "index_fill",
    "index_fill_",
    "index_reduce",
    "index_reduce_",
    "index_reduce_out",
    "index_select_backward",
    "masked_scatter_backward",
    "put",
    "put_",
    "put_out",
    "take",
    "take_along_dim",
    "take_along_dim_out",
    "take_out",
    "upsample_bicubic2d_backward",
    "upsample_bicubic2d_backward_grad_input",
    "upsample_bilinear2d",
    "upsample_bilinear2d_backward",
    "upsample_bilinear2d_backward_grad_input",
    "upsample_lanczos2d_aa_backward",
    "upsample_lanczos2d_aa_backward_grad_input",
    "upsample_linear1d_backward",
    "upsample_nearest1d_backward",
    "upsample_nearest1d_backward_grad_input",
    "upsample_nearest2d_backward",
    "upsample_nearest2d_backward_grad_input",
    "upsample_nearest3d_backward",
    "upsample_nearest3d_backward_grad_input",
    "upsample_trilinear3d",
    "upsample_trilinear3d_backward",
    "cholesky",
    "cholesky_inverse",
    "cholesky_solve",
    "detach_copy",
    "geqrf",
    "inverse",
    "ldl_factor_ex",
    "linalg__powsum",
    "linalg_cholesky",
    "linalg_cholesky_ex",
    "linalg_cond",
    "linalg_cross",
    "linalg_det",
    "linalg_eig",
    "linalg_eigh",
    "linalg_eigvalsh",
    "linalg_householder_product",
    "linalg_inv",
    "linalg_inv_ex",
    "linalg_ldl_factor",
    "linalg_ldl_solve",
    "linalg_lstsq",
    "linalg_lu",
    "linalg_lu_factor",
    "linalg_lu_factor_ex",
    "linalg_lu_solve",
    "linalg_matrix_exp",
    "linalg_matrix_norm",
    "linalg_matrix_power",
    "linalg_matrix_rank",
    "linalg_matrix_sqrth",
    "linalg_pinv",
    "linalg_polar",
    "linalg_qr",
    "linalg_slogdet",
    "linalg_solve",
    "linalg_solve_ex",
    "linalg_solve_triangular",
    "linalg_tensorinv",
    "linalg_tensorsolve",
    "linalg_vander",
    "logdet",
    "lu_unpack",
    "matrix_exp_backward",
    "matrix_power",
    "orgqr",
    "ormqr",
    "pinverse",
    "slogdet",
    "triangular_indices",
    "triangular_solve",
    "_cholesky_solve_helper",
    "_dyn_quant_pack_4bit_weight",
    "_linalg_det",
    "_linalg_slogdet",
    "_linalg_solve_ex",
    "_lu_with_info",
    "_saturate_weight_to_fp16",
    "_spsolve",
    "_adaptive_avg_pool2d_backward",
    "_adaptive_avg_pool3d",
    "_adaptive_avg_pool3d_backward",
    "_convert_indices_from_coo_to_csr",
    "_convert_indices_from_coo_to_csr_out",
    "_convert_indices_from_csr_to_coo",
    "_convert_indices_from_csr_to_coo_out",
    "_convert_weight_to_int4pack",
    "_convolution_double_backward",
    "_slow_conv2d_backward",
    "_slow_conv2d_forward",
    "adaptive_avg_pool2d",
    "adaptive_avg_pool2d_out",
    "adaptive_avg_pool3d",
    "adaptive_avg_pool3d_backward_grad_input",
    "adaptive_avg_pool3d_out",
    "adaptive_max_pool2d",
    "adaptive_max_pool2d_backward",
    "adaptive_max_pool3d",
    "adaptive_max_pool3d_backward",
    "conv_depthwise3d",
    "conv_tbc",
    "conv_tbc_backward",
    "conv_tbc_out",
    "conv_transpose3d",
    "convolution",
    "convolution_backward",
    "convolution_backward_out",
    "convolution_backward_overrideable",
    "convolution_backward_overrideable_out",
    "convolution_overrideable",
    "convolution_overrideable_out",
    "cudnn_convolution_transpose",
    "fractional_max_pool2d",
    "fractional_max_pool2d_backward",
    "fractional_max_pool3d",
    "fractional_max_pool3d_backward",
    "im2col",
    "max_pool1d",
    "max_pool1d_with_indices",
    "max_pool3d_with_indices_backward",
    "max_unpool2d",
    "max_unpool3d",
    "mkldnn_reorder_conv2d_weight",
    "mkldnn_reorder_conv2d_weight_out",
    "quantized_max_pool1d",
    "quantized_max_pool1d_out",
    "quantized_max_pool2d",
    "quantized_max_pool2d_out",
    "quantized_max_pool3d",
    "quantized_max_pool3d_out",
    "slow_conv_dilated2d",
    "slow_conv_dilated2d_out",
    "slow_conv_dilated3d",
    "slow_conv_dilated3d_out",
    "slow_conv_transpose2d",
    "slow_conv_transpose3d",
    "thnn_conv2d",
    "argsort",
    "binomial",
    "bucketize",
    "cauchy",
    "fft_ifftshift",
    "fft_irfftn",
    "fft_rfft",
    "geometric",
    "gru",
    "gru_cell",
    "is_nonzero",
    "istft",
    "log_normal",
    "log_normal_",
    "lstm",
    "lstm_cell",
    "mkldnn_rnn_layer",
    "msort",
    "nonzero_static",
    "normal_functional",
    "poisson",
    "quantize_per_channel",
    "quantize_per_channel_out",
    "quantize_per_tensor",
    "quantize_per_tensor_out",
    "quantized_gru",
    "quantized_lstm",
    "randint",
    "randint_like",
    "replication_pad2d",
    "replication_pad2d_out",
    "rnn_relu",
    "rnn_relu_cell",
    "rnn_tanh",
    "rnn_tanh_cell",
    "searchsorted",
    "unique_dim",
    "unique_dim_consecutive",
    "_dirichlet_grad",
    "_native_multi_head_attention",
    "_philox_uniform_",
    "_sample_dirichlet",
    "_scaled_dot_product_attention_math",
    "_sobol_engine_ff_",
    "_sobol_engine_initialize_state_",
    "_sobol_engine_scramble_",
    "_thnn_differentiable_gru_cell_backward",
    "_thnn_fused_gru_cell",
    "_thnn_fused_lstm_cell",
    "_thnn_fused_lstm_cell_backward",
    "cross_attention",
    "cudnn_attention_backward",
    "flash_attention_backward",
    "reflection_pad2d_backward",
    "reflection_pad3d",
    "replication_pad3d_backward",
    "thnn_differentiable_lstm_cell_backward",
    "thnn_fused_gru_cell_backward",
    "topk_w8a16_fp8",
    "underscore_sobol_engine_draw",
    "ccol_indices_copy",
    "coalesce",
    "col_indices",
    "col_indices_copy",
    "copy_sparse_to_sparse_",
    "crow_indices",
    "crow_indices_copy",
    "indices_copy",
    "nested_to_padded_tensor",
    "row_indices_copy",
    "scaled_mm_out",
    "scatter_reduce",
    "sparse_compressed_tensor",
    "sparse_coo_tensor",
    "sparse_csc_tensor",
    "sparse_csr_tensor",
    "sparse_mask",
    "sparse_resize_",
    "to_dense_backward",
    "values_copy",
    "_coalesced_",
    "_indices_copy",
    "_jagged_to_padded_dense_forward",
    "_nested_from_padded",
    "_nested_from_padded_and_nested_example",
    "_nested_from_padded_tensor",
    "_nested_select_backward",
    "_nested_tensor_from_mask",
    "_nested_tensor_from_mask_left_aligned",
    "_nested_tensor_softmax_with_shape",
    "_nested_view_from_jagged_copy",
    "_pack_padded_sequence",
    "_sparse_log_softmax",
    "_sparse_log_softmax_backward_data",
    "_sparse_mask_projection",
    "_sparse_semi_structured_apply",
    "_sparse_semi_structured_apply_dense",
    "_sparse_semi_structured_linear",
    "_sparse_semi_structured_tile",
    "_sparse_softmax",
    "_sparse_softmax_backward_data",
    "_validate_sparse_coo_tensor_args",
    "_validate_sparse_csc_tensor_args",
    "_values_copy",
    "padded_dense_to_jagged_forward",
    "reflection_pad1d_backward",
    "reflection_pad3d_out",
    "resize",
    "resize_",
    "resize_as",
    "resize_as_",
    "scaled_grouped_mm",
    "scaled_mm",
    "sparse_broadcast_to",
    "sparse_bsc_tensor_unsafe",
    "sparse_bsr_tensor_unsafe",
    "sparse_csc_tensor_unsafe",
    "svd",
    "tensordot_out",
    "to_sparse_semi_structured",
    "acosh",
    "acosh_",
    "acosh_out",
    "amin",
    "arccos",
    "arcsin",
    "arctanh",
    "argwhere",
    "asin",
    "atanh",
    "atanh_",
    "bartlett_window",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "bitwise_xor_scalar",
    "bitwise_xor_scalar_",
    "bitwise_xor_scalar_tensor",
    "bitwise_xor_tensor",
    "bitwise_xor_tensor_",
    "blackman_window",
    "copysign_",
    "deg2rad",
    "fix_",
    "fmax",
    "fmax_out",
    "frac_",
    "frobenius_norm",
    "gcd_",
    "hamming_window",
    "hardshrink",
    "hardshrink_out",
    "hardsigmoid_",
    "hardswish",
    "hardswish_out",
    "hardtanh",
    "hardtanh_",
    "hardtanh_out",
    "heaviside",
    "heaviside_",
    "heaviside_out",
    "huber_loss",
    "kaiser_window",
    "kl_div",
    "l1_loss",
    "lcm",
    "log1p",
    "log2",
    "log_sigmoid_forward",
    "logaddexp2",
    "logaddexp2_out",
    "mish",
    "mish_",
    "nan_to_num_",
    "nanmean",
    "nansum",
    "negative_",
    "nextafter",
    "nextafter_",
    "norm",
    "rad2deg",
    "ravel",
    "relu6_",
    "reshape_as",
    "row_stack",
    "sign",
    "sinc",
    "smm",
    "sparse_sampled_addmm",
    "sparse_sampled_addmm_out",
    "sspaddmm",
    "sspaddmm_out",
    "standard_gamma",
    "standard_gamma_grad",
    "std_mean",
    "tensordot",
    "transpose_copy",
    "unbind_copy",
    "unfold_copy",
    "view_as_complex_copy",
    "view_as_real_copy",
    "view_copy",
    "weight_int4pack_mm",
    "weight_int8pack_mm",
]
