import pytest
import torch

from .rwkv_ka_fusion import rwkv_ka_fusion

T_CASES = [16, 64, 256, 1024]


@pytest.mark.parametrize("T", T_CASES)
def test_rwkv_ka_fusion(T):
    torch.manual_seed(0)
    H = 8
    N = 64
    C = H * N
    k = torch.rand(T, C, dtype=torch.float32, device="cpu")
    kk = torch.rand(C, dtype=torch.float32, device="cpu")
    a = torch.rand(T, C, dtype=torch.float32, device="cpu")
    ka = torch.rand(C, dtype=torch.float32, device="cpu")

    o_k, o_kk, o_kka = rwkv_ka_fusion(k, kk, a, ka, H, N)

    ref_o_kk = torch.nn.functional.normalize(
        (k.double() * kk.double()).view(T, H, N), dim=-1, p=2.0
    ).view(T, C)
    ref_o_k = k.double() * (1 + (a.double() - 1) * ka.double())
    ref_o_kka = ref_o_kk * a.double()

    assert o_k.shape == k.shape
    assert o_kk.shape == k.shape
    assert o_kka.shape == k.shape
    torch.testing.assert_close(
        o_k, ref_o_k.to(torch.float32), rtol=1e-4, atol=1e-4, equal_nan=True
    )
    torch.testing.assert_close(
        o_kk, ref_o_kk.to(torch.float32), rtol=1e-4, atol=1e-4, equal_nan=True
    )
    torch.testing.assert_close(
        o_kka, ref_o_kka.to(torch.float32), rtol=1e-4, atol=1e-4, equal_nan=True
    )


def test_rwkv_ka_fusion_1d():
    torch.manual_seed(0)
    H = 8
    N = 64
    C = H * N
    k = torch.rand(C, dtype=torch.float32, device="cpu")
    kk = torch.rand(C, dtype=torch.float32, device="cpu")
    a = torch.rand(C, dtype=torch.float32, device="cpu")
    ka = torch.rand(C, dtype=torch.float32, device="cpu")

    o_k, o_kk, o_kka = rwkv_ka_fusion(k, kk, a, ka, H, N)

    ref_o_kk = torch.nn.functional.normalize(
        (k.double() * kk.double()).view(1, H, N), dim=-1, p=2.0
    ).view(C)
    ref_o_k = k.double() * (1 + (a.double() - 1) * ka.double())
    ref_o_kka = ref_o_kk * a.double()

    assert o_k.shape == k.shape
    torch.testing.assert_close(
        o_k, ref_o_k.to(torch.float32), rtol=1e-4, atol=1e-4, equal_nan=True
    )
    torch.testing.assert_close(
        o_kk, ref_o_kk.to(torch.float32), rtol=1e-4, atol=1e-4, equal_nan=True
    )
    torch.testing.assert_close(
        o_kka, ref_o_kka.to(torch.float32), rtol=1e-4, atol=1e-4, equal_nan=True
    )
