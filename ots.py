import hashlib
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from charm.toolbox.pairinggroup import G1, ZR, PairingGroup


def _pack_bytes(*parts: bytes) -> bytes:
    """
    Unambiguously concatenates variable-length byte strings using
    4-byte big-endian length prefixes.
    """
    out = bytearray()
    for part in parts:
        out.extend(len(part).to_bytes(4, byteorder="big"))
        out.extend(part)
    return bytes(out)


def _unpack_bytes(data: bytes) -> Tuple[bytes, ...]:
    """Unpacks a byte string produced by `_pack_bytes` into its original parts."""
    parts = []
    idx = 0
    total = len(data)
    while idx < total:
        if idx + 4 > total:
            raise ValueError("Truncated length prefix in packed bytes.")
        length = int.from_bytes(data[idx : idx + 4], byteorder="big")
        idx += 4
        if idx + length > total:
            raise ValueError("Truncated payload in packed bytes.")
        parts.append(data[idx : idx + length])
        idx += length
    return tuple(parts)


@dataclass
class OneTimeSigningKey:
    """Stateful wrapper around a one-time signing scalar to prevent key reuse."""
    sk: Any
    vk: Any
    used: bool = False


class SchnorrOTS:
    """
    Standard Schnorr One-Time Signature (sEUF-1-CMA) over the BN254 G1 group
    without fixed-base precomputation. Enforces single-use signing state.
    """

    def __init__(
        self,
        group: PairingGroup,
        g: Optional[Any] = None,
        generator: Optional[Any] = None,
    ) -> None:
        self.group = group
        base = g if g is not None else generator
        if base is not None:
            # Clone the generator so element-level state (e.g., initPP) stays isolated
            self.g = group.deserialize(group.serialize(base))
        else:
            self.g = group.random(G1)

    def _challenge(self, vk: Any, r_elem: Any, msg: bytes) -> Any:
        """
        Computes the Fiat-Shamir challenge c = H(vk || R || msg) in Zr.
        Uses SHA-256 over length-prefixed bytes before reducing into Zr to avoid
        C-string null-byte truncation in Charm's native group.hash wrapper.
        """
        payload = _pack_bytes(
            b"VOBE_SCHNORR_OTS_CHAL_V1",
            self.group.serialize(vk),
            self.group.serialize(r_elem),
            msg,
        )
        digest = hashlib.sha256(payload).digest()
        return self.group.init(ZR, int.from_bytes(digest, byteorder="big"))

    def keygen(self) -> Tuple[Any, OneTimeSigningKey]:
        """Generates a fresh one-time key pair (vk, ssk)."""
        sk = self.group.random(ZR)
        vk = self.g ** sk
        ssk = OneTimeSigningKey(sk=sk, vk=vk, used=False)
        return vk, ssk

    def sign(self, ssk: Any, msg: bytes, allow_reuse_for_bench: bool = False) -> Dict[str, Any]:
        """
        Signs `msg` using the one-time signing key `ssk`.
        Raises RuntimeError if `ssk` has already been used to sign a message.
        """
        if isinstance(ssk, OneTimeSigningKey):
            if ssk.used and not allow_reuse_for_bench:
                raise RuntimeError("One-time signing key has already been used.")
            if not allow_reuse_for_bench:
                ssk.used = True
            sk = ssk.sk
            vk = ssk.vk
        else:
            # Fallback if a raw ZR scalar is passed directly
            sk = ssk
            vk = self.g ** sk

        k = self.group.random(ZR)
        r_elem = self.g ** k
        c = self._challenge(vk, r_elem, msg)
        sigma = k + c * sk
        return {"R": r_elem, "sigma": sigma}

    def verify(self, vk: Any, msg: bytes, sig: Dict[str, Any]) -> bool:
        """Verifies signature `{"R": R, "sigma": s}` against `vk` and `msg`."""
        if not isinstance(sig, dict) or "R" not in sig or "sigma" not in sig:
            return False
        r_elem = sig["R"]
        sigma = sig["sigma"]
        try:
            c = self._challenge(vk, r_elem, msg)
            lhs = (self.g ** sigma) * (vk ** (-c))
            return bool(lhs == r_elem)
        except Exception:
            return False

    def serialize_vk(self, vk: Any) -> bytes:
        """Serializes a verification key `vk` in G1 into bytes."""
        return self.group.serialize(vk)

    def deserialize_vk(self, data: bytes) -> Any:
        """Deserializes bytes back into a verification key `vk` in G1."""
        return self.group.deserialize(data)

    def serialize_sig(self, sig: Dict[str, Any]) -> bytes:
        """Serializes a signature dict `{"R": R, "sigma": s}` into bytes."""
        return _pack_bytes(
            self.group.serialize(sig["R"]),
            self.group.serialize(sig["sigma"]),
        )

    def deserialize_sig(self, data: bytes) -> Dict[str, Any]:
        """Deserializes bytes back into a signature dict `{"R": R, "sigma": s}`."""
        r_bytes, sigma_bytes = _unpack_bytes(data)
        return {
            "R": self.group.deserialize(r_bytes),
            "sigma": self.group.deserialize(sigma_bytes),
        }


class SchnorrOTS_PreComp(SchnorrOTS):
    """
    Optimized Schnorr One-Time Signature utilizing fixed-base precomputation
    (`initPP()`) on the shared system generator `g` to accelerate KeyGen,
    Sign, and Verify.

    Note: Per-ciphertext verification keys `vk` are NOT precomputed because
    each one-time key is verified only once.
    """

    def __init__(
        self,
        group: PairingGroup,
        g: Optional[Any] = None,
        generator: Optional[Any] = None,
    ) -> None:
        super().__init__(group=group, g=g, generator=generator)
        # Build fixed-base precomputation table on the isolated generator instance
        self.g.initPP()


def _self_test_and_bench(curve: str = "BN254", iters: int = 200) -> None:
    """Runs functional correctness tests and a quick latency comparison."""
    group = PairingGroup(curve)
    shared_g = group.random(G1)

    ots_std = SchnorrOTS(group, generator=shared_g)
    ots_opt = SchnorrOTS_PreComp(group, generator=shared_g)

    msg = os.urandom(64)
    tampered_msg = os.urandom(64)

    for label, scheme in [("SchnorrOTS", ots_std), ("SchnorrOTS_PreComp", ots_opt)]:
        vk, ssk = scheme.keygen()
        sig = scheme.sign(ssk, msg)

        # 1. Serialization round-trip
        vk_restored = scheme.deserialize_vk(scheme.serialize_vk(vk))
        sig_restored = scheme.deserialize_sig(scheme.serialize_sig(sig))
        assert scheme.verify(vk_restored, msg, sig_restored), f"{label}: serialized verification failed"

        # 2. Completeness & unforgeability
        assert scheme.verify(vk, msg, sig), f"{label}: valid signature rejected"
        assert not scheme.verify(vk, tampered_msg, sig), f"{label}: tampered message accepted"

        wrong_vk, _ = scheme.keygen()
        assert not scheme.verify(wrong_vk, msg, sig), f"{label}: wrong vk accepted"

        forged_sig = {"R": sig["R"], "sigma": sig["sigma"] + group.init(ZR, 1)}
        assert not scheme.verify(vk, msg, forged_sig), f"{label}: forged signature accepted"

        # 3. One-time state lock
        try:
            scheme.sign(ssk, b"second_message_reuse_attempt")
            raise AssertionError(f"{label}: allowed reuse of one-time signing key")
        except RuntimeError:
            pass

    print(f"[PASS] Functional, serialization & state-lock self-tests passed on {curve}.\n")

    def measure(fn, n: int) -> float:
        for _ in range(20):
            fn()
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.mean(times)

    vk_s, ssk_s = ots_std.keygen()
    sig_s = ots_std.sign(ssk_s, msg, allow_reuse_for_bench=True)

    vk_o, ssk_o = ots_opt.keygen()
    sig_o = ots_opt.sign(ssk_o, msg, allow_reuse_for_bench=True)

    print(f"{'Scheme':<20} | {'KeyGen (ms)':>11} | {'Sign (ms)':>11} | {'Verify (ms)':>11}")
    print("-" * 62)
    print(
        f"{'SchnorrOTS':<20} | "
        f"{measure(ots_std.keygen, iters):>11.4f} | "
        f"{measure(lambda: ots_std.sign(ssk_s, msg, allow_reuse_for_bench=True), iters):>11.4f} | "
        f"{measure(lambda: ots_std.verify(vk_s, msg, sig_s), iters):>11.4f}"
    )
    print(
        f"{'SchnorrOTS_PreComp':<20} | "
        f"{measure(ots_opt.keygen, iters):>11.4f} | "
        f"{measure(lambda: ots_opt.sign(ssk_o, msg, allow_reuse_for_bench=True), iters):>11.4f} | "
        f"{measure(lambda: ots_opt.verify(vk_o, msg, sig_o), iters):>11.4f}"
    )


if __name__ == "__main__":
    _self_test_and_bench()
