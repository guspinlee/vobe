"""
O-BIBE & VOBE Communication and Storage Size Calculator (Curve: BN254)

Computes exact byte sizes for both the underlying O-BIBE primitive and the full
VOBE construction across arbitrary batch sizes B, parameterized by BN254
group element sizes and cryptographic primitive sizes.
"""

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class BN254GroupSizes:
    """Byte sizes of BN254 pairing group elements and scalars."""
    g1: int  # |G1|
    g2: int  # |G2|
    gt: int  # |GT|
    zr: int  # |Zr|


@dataclass(frozen=True)
class PrimitiveSizes:
    """Byte sizes of auxiliary cryptographic building blocks in VOBE."""
    ots_vk: int     # |VK_OTS|: One-Time Signature verification key size (e.g., 1 * |G1|)
    ots_sig: int    # |OTS.Sigma|: One-Time Signature signature size (e.g., 1 * |G1| + 1 * |Zr|)
    ske_ct: int     # |CT_SKE|: Symmetric-Key Encryption ciphertext payload size (e.g., 32 B)
    ext_r: int      # |Ext_r|: Randomness extractor seed size (e.g., 32 B)
    eta: int        # |eta|: Target collision-resistant hash (TCR) output size (e.g., 16 B)
    s_tcr: int      # |s_tcr|: Per-ciphertext TCR seed size (e.g., 16 B)


# Standard BN254 Presets
BN254_COMPRESSED = BN254GroupSizes(g1=32, g2=64, gt=384, zr=32)
BN254_COMPRESSED_GT_HALF = BN254GroupSizes(g1=32, g2=64, gt=192, zr=32)
BN254_UNCOMPRESSED = BN254GroupSizes(g1=64, g2=128, gt=384, zr=32)


@dataclass
class OBIBESizeCalculator:
    """
    Computes exact byte sizes for the O-BIBE primitive:
      - PK_OB   = 1 * G1 + (B + 2) * G2
      - MK_OB   = 2 * G2 + 2 * Zr
      - EK_OB   = 4 * G1 + 1 * GT
      - CH_OB   = 3 * G1
      - DIG     = 1 * G2
      - RK_OB   = 2 * Zr
      - DK_OB   = 2 * G2 + 1 * Zr
      - TK_OB   = 2 * G2 + 1 * Zr
      - WT_i,OB = 3 * G1
      - TT_i,OB = 2 * GT
    """
    group: BN254GroupSizes

    def compute_for_batch(self, batch_size: int) -> Dict[str, int]:
        if batch_size < 1:
            raise ValueError("Batch size B must be >= 1.")

        g = self.group
        pk = 1 * g.g1 + (batch_size + 2) * g.g2
        mk = 2 * g.g2 + 2 * g.zr
        ek = 4 * g.g1 + 1 * g.gt
        ch = 3 * g.g1
        dig = 1 * g.g2
        rk = 2 * g.zr
        dk = 2 * g.g2 + 1 * g.zr
        tk = 2 * g.g2 + 1 * g.zr
        wt_1 = 3 * g.g1
        tt_1 = 2 * g.gt

        return {
            "B": batch_size,
            "PK": pk,
            "MK": mk,
            "EK": ek,
            "CH(1)": ch,
            "CH(B)": batch_size * ch,
            "DIG": dig,
            "RK": rk,
            "DK": dk,
            "TK": tk,
            "WT(1)": wt_1,
            "WT(B)": batch_size * wt_1,
            "TT(1)": tt_1,
            "TT(B)": batch_size * tt_1,
        }

    def print_table(self, batch_sizes: List[int], title: str) -> None:
        print(f"=== {title} ===")
        sep = "-" * 121
        print(sep)
        print(
            f"{'B':>4} | {'PK':>6} | {'MK':>5} | {'EK':>5} | {'CH(1)':>5} | "
            f"{'CH(B)':>7} | {'DIG':>4} | {'RK':>4} | {'DK':>5} | {'TK':>5} | "
            f"{'WT(1)':>5} | {'WT(B)':>7} | {'TT(1)':>5} | {'TT(B)':>7}"
        )
        print(sep)
        for b in batch_sizes:
            r = self.compute_for_batch(b)
            print(
                f"{r['B']:>4} | {r['PK']:>6} | {r['MK']:>5} | {r['EK']:>5} | "
                f"{r['CH(1)']:>5} | {r['CH(B)']:>7} | {r['DIG']:>4} | {r['RK']:>4} | "
                f"{r['DK']:>5} | {r['TK']:>5} | {r['WT(1)']:>5} | {r['WT(B)']:>7} | "
                f"{r['TT(1)']:>5} | {r['TT(B)']:>7}"
            )
        print(sep + "\n")


@dataclass
class VOBESizeCalculator:
    """
    Computes exact byte sizes for VOBE built atop O-BIBE and auxiliary primitives:
      - VOBE.PK   = PK_OB + Ext_r
      - VOBE.MK   = MK_OB
      - VOBE.EK   = EK_OB + Ext_r
      - VOBE.CT_i = VK_OTS + CH_OB + CT_SKE + eta + s_tcr + OTS.Sigma
      - VOBE.RT   = RK_OB + B * (Zr + CT_SKE + eta + s_tcr) + Zr
      - VOBE.TK   = TK_OB
      - VOBE.WT_i = WT_{i,OB} + VK_{i,OTS}
      - VOBE.TT_i = TT_{i,OB}
      - Online(B) = TK + WT(B) + TT(B)
    """
    group: BN254GroupSizes
    prims: PrimitiveSizes

    def __post_init__(self) -> None:
        self.obibe = OBIBESizeCalculator(self.group)

    def compute_for_batch(self, batch_size: int) -> Dict[str, int]:
        ob = self.obibe.compute_for_batch(batch_size)
        g = self.group
        p = self.prims

        pk = ob["PK"] + p.ext_r
        mk = ob["MK"]
        ek = ob["EK"] + p.ext_r

        ct_1 = p.ots_vk + ob["CH(1)"] + p.ske_ct + p.eta + p.s_tcr + p.ots_sig
        ct_b = batch_size * ct_1

        rt = ob["RK"] + batch_size * (g.zr + p.ske_ct + p.eta + p.s_tcr) + g.zr
        tk = ob["TK"]

        wt_1 = ob["WT(1)"] + p.ots_vk
        wt_b = batch_size * wt_1

        tt_1 = ob["TT(1)"]
        tt_b = batch_size * tt_1

        online_b = tk + wt_b + tt_b

        return {
            "B": batch_size,
            "PK": pk,
            "MK": mk,
            "EK": ek,
            "CT(1)": ct_1,
            "CT(B)": ct_b,
            "RT": rt,
            "TK": tk,
            "WT(1)": wt_1,
            "WT(B)": wt_b,
            "TT(1)": tt_1,
            "TT(B)": tt_b,
            "Online(B)": online_b,
        }

    def print_table(self, batch_sizes: List[int], title: str) -> None:
        print(f"=== {title} ===")
        sep = "-" * 115
        print(sep)
        print(
            f"{'B':>4} | {'PK':>6} | {'MK':>5} | {'EK':>5} | {'CT(1)':>5} | "
            f"{'CT(B)':>7} | {'RT':>6} | {'TK':>5} | {'WT(1)':>5} | {'WT(B)':>7} | "
            f"{'TT(1)':>5} | {'TT(B)':>7} | {'Online(B)':>9}"
        )
        print(sep)
        for b in batch_sizes:
            r = self.compute_for_batch(b)
            print(
                f"{r['B']:>4} | {r['PK']:>6} | {r['MK']:>5} | {r['EK']:>5} | "
                f"{r['CT(1)']:>5} | {r['CT(B)']:>7} | {r['RT']:>6} | {r['TK']:>5} | "
                f"{r['WT(1)']:>5} | {r['WT(B)']:>7} | {r['TT(1)']:>5} | {r['TT(B)']:>7} | "
                f"{r['Online(B)']:>9}"
            )
        print(sep + "\n")


def make_default_primitives(group: BN254GroupSizes) -> PrimitiveSizes:
    """Constructs standard 128-bit security primitive byte sizes for a given group."""
    return PrimitiveSizes(
        ots_vk=1 * group.g1,
        ots_sig=1 * group.g1 + 1 * group.zr,
        ske_ct=48,     # AES-256-CTR ciphertext payload (32 B) with IV (16 B)
        ext_r=32,      # HKDF-Extract seed Ext_r (32 B)
        eta=16,        # 128-bit TCR output eta (16 B)
        s_tcr=16,      # 128-bit per-ciphertext TCR seed s_tcr (16 B)
    )


def main(custom_batches: Optional[List[int]] = None) -> None:
    batches = custom_batches if custom_batches else [1, 8, 16, 32, 64, 128]

    # 1. O-BIBE Component Sizes (BN254 Compressed)
    obibe_comp = OBIBESizeCalculator(group=BN254_COMPRESSED)
    obibe_comp.print_table(
        batches,
        "O-BIBE Communication & Storage Size (Curve: BN254 Compressed, Unit: Bytes)",
    )

    # 2. VOBE Component Sizes (BN254 Compressed)
    vobe_comp = VOBESizeCalculator(
        group=BN254_COMPRESSED,
        prims=make_default_primitives(BN254_COMPRESSED),
    )
    vobe_comp.print_table(
        batches,
        "VOBE Communication & Storage Size (Curve: BN254 Compressed, Unit: Bytes)",
    )

    # 3. VOBE Component Sizes (BN254 Uncompressed)
    vobe_uncomp = VOBESizeCalculator(
        group=BN254_UNCOMPRESSED,
        prims=make_default_primitives(BN254_UNCOMPRESSED),
    )
    vobe_uncomp.print_table(
        batches,
        "VOBE Communication & Storage Size (Curve: BN254 Uncompressed, Unit: Bytes)",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute O-BIBE & VOBE sizes on BN254.")
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 8, 16, 32, 64, 128],
        help="List of batch sizes B to evaluate (default: 1 8 16 32 64 128)",
    )
    args = parser.parse_args()
    main(args.batches)
