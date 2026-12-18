"""
Cryptographic primitives for O-BIBE and VOBE instantiations over BN254.

Security parameter: lambda = 128 bits (LAMBDA_BYTES = 16, TWO_LAMBDA_BYTES = 32).
- H_id (HF): Unkeyed 256-bit collision-resistant hash (SHA-256) with domain separation.
- TF: 128-bit target collision-resistant (TCR) hash instantiated with a 128-bit public seed s_tf.
- PRF: Domain-separated HMAC-SHA256 taking a 128-bit key and returning a 256-bit output
  (directly usable as an AES-256-CTR key).
- RandomnessExtractor (Ext): HKDF-Extract (HMAC-SHA256) taking a 256-bit public seed s_ext
  and a group element in G_T, returning a 128-bit uniform key.
- SKE: IND-CPA secure AES-256-CTR (256-bit key, 128-bit random IV, no redundant MAC tag).
"""

import ctypes
import ctypes.util
import hashlib
import hmac
import os
from typing import Any, Optional, Union

from charm.toolbox.pairinggroup import GT, PairingGroup
from charm.toolbox.symcrypto import SymmetricCryptoAbstraction

try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    HAS_CRYPTOGRAPHY = True
except ImportError:
    HAS_CRYPTOGRAPHY = False

try:
    from Crypto.Cipher import AES as PyCryptoAES
    HAS_PYCRYPTODOME = True
except ImportError:
    HAS_PYCRYPTODOME = False


def _load_openssl_libcrypto() -> Optional[ctypes.CDLL]:
    """Loads system OpenSSL libcrypto and binds EVP_aes_256_ctr signatures."""
    lib_path = ctypes.util.find_library("crypto")
    if not lib_path:
        return None
    try:
        lib = ctypes.CDLL(lib_path)
        lib.EVP_CIPHER_CTX_new.restype = ctypes.c_void_p
        lib.EVP_CIPHER_CTX_free.argtypes = [ctypes.c_void_p]
        lib.EVP_aes_256_ctr.restype = ctypes.c_void_p

        lib.EVP_EncryptInit_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p
        ]
        lib.EVP_EncryptInit_ex.restype = ctypes.c_int
        lib.EVP_EncryptUpdate.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int
        ]
        lib.EVP_EncryptUpdate.restype = ctypes.c_int
        lib.EVP_EncryptFinal_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)
        ]
        lib.EVP_EncryptFinal_ex.restype = ctypes.c_int

        lib.EVP_DecryptInit_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p
        ]
        lib.EVP_DecryptInit_ex.restype = ctypes.c_int
        lib.EVP_DecryptUpdate.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int
        ]
        lib.EVP_DecryptUpdate.restype = ctypes.c_int
        lib.EVP_DecryptFinal_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)
        ]
        lib.EVP_DecryptFinal_ex.restype = ctypes.c_int
        return lib
    except (OSError, AttributeError):
        return None


_LIBCRYPTO = _load_openssl_libcrypto()


LAMBDA_BITS = 128
LAMBDA_BYTES = LAMBDA_BITS // 8          # 16 bytes (lambda)
TWO_LAMBDA_BYTES = 2 * LAMBDA_BYTES      # 32 bytes (2 * lambda)


def _to_bytes(data: Union[str, bytes, bytearray]) -> bytes:
    """Converts strings or byte-like objects into immutable bytes."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, str):
        return data.encode("utf-8")
    raise TypeError(f"Expected str or bytes, got {type(data).__name__}")


def pack_bytes(*parts: bytes) -> bytes:
    """
    Unambiguously serializes multiple byte strings using 4-byte big-endian
    length prefixes to prevent concatenation collisions.
    """
    out = bytearray()
    for part in parts:
        if not isinstance(part, (bytes, bytearray)):
            raise TypeError(f"Expected bytes, got {type(part).__name__}")
        out.extend(len(part).to_bytes(4, "big"))
        out.extend(part)
    return bytes(out)


def H_id(*parts: bytes) -> bytes:
    """
    H_id (HF): {0,1}^* -> {0,1}^{2*lambda} (32 bytes = 256 bits)
    Unkeyed collision-resistant hash instantiated with domain-separated SHA-256.
    """
    h = hashlib.sha256()
    h.update(b"VOBE_HID_DOMAIN_SEP")
    h.update(pack_bytes(*parts))
    return h.digest()


# Alias matching HF notation in the specification table
HF = H_id


class TCRHash:
    """
    TF: {0,1}^{lambda} x {0,1}^* -> {0,1}^{lambda} (16 bytes = 128 bits)
    Target Collision-Resistant (TCR) hash family parameterized by a 128-bit
    public seed s_tf included in the public parameters PP.
    """

    @staticmethod
    def setup() -> bytes:
        """Samples a uniform 128-bit (16-byte) public seed s_tf."""
        return os.urandom(LAMBDA_BYTES)

    @staticmethod
    def hash(seed: bytes, *parts: bytes) -> bytes:
        """Evaluates TF_{seed}(parts) = Trunc_128(SHA-256(domain || seed || pack(parts)))."""
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != LAMBDA_BYTES:
            raise ValueError(f"TCR public seed s_tf must be exactly {LAMBDA_BYTES} bytes.")
        h = hashlib.sha256()
        h.update(b"VOBE_TF_DOMAIN_SEP")
        h.update(seed)
        h.update(pack_bytes(*parts))
        return h.digest()[:LAMBDA_BYTES]


def TF(seed: bytes, *parts: bytes) -> bytes:
    """Functional wrapper for TCRHash.hash(seed, *parts)."""
    return TCRHash.hash(seed, *parts)


def PRF(key: bytes, *parts: bytes) -> bytes:
    """
    PRF: {0,1}^{lambda} x {0,1}^* -> {0,1}^{2*lambda} (32 bytes = 256 bits)
    Domain-separated HMAC-SHA256 keyed with a 128-bit secret key.
    Outputs 256 bits so it can directly serve as an AES-256-CTR key.
    """
    if not isinstance(key, (bytes, bytearray)) or len(key) != LAMBDA_BYTES:
        raise ValueError(f"PRF key must be exactly {LAMBDA_BYTES} bytes.")
    mac = hmac.new(key, digestmod=hashlib.sha256)
    mac.update(b"VOBE_PRF_DOMAIN_SEP")
    mac.update(pack_bytes(*parts))
    return mac.digest()


class RandomnessExtractor:
    """
    Ext: G_T x {0,1}^{2*lambda} -> {0,1}^{lambda}
    Computational randomness extractor based on HKDF-Extract (HMAC-SHA256)
    using a 256-bit (32-byte) public seed s_ext.
    """

    @staticmethod
    def setup() -> bytes:
        """Samples a uniform 2*lambda-bit (32-byte) public seed s_ext."""
        return os.urandom(TWO_LAMBDA_BYTES)

    @staticmethod
    def extract(group: PairingGroup, seed: bytes, k_gt: Any) -> bytes:
        """Extracts a lambda-bit (16-byte) uniform key from K in G_T and public seed s_ext."""
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != TWO_LAMBDA_BYTES:
            raise ValueError(f"Extractor seed s_ext must be {TWO_LAMBDA_BYTES} bytes.")
        k_bytes = group.serialize(k_gt)
        mac = hmac.new(seed, digestmod=hashlib.sha256)
        mac.update(b"VOBE_EXT_DOMAIN_SEP")
        mac.update(k_bytes)
        return mac.digest()[:LAMBDA_BYTES]


class SKE:
    """
    Symmetric-Key Encryption (IND-CPA secure AES-256-CTR).
    Operates with a 256-bit (32-byte) key and a 128-bit (16-byte) random IV,
    without redundant authentication tags.
    """

    IV_BYTES = 16

    @staticmethod
    def _validate_key(key: bytes) -> None:
        if not isinstance(key, (bytes, bytearray)) or len(key) != TWO_LAMBDA_BYTES:
            raise ValueError(
                f"AES-256-CTR key must be {TWO_LAMBDA_BYTES} bytes (256 bits)."
            )

    @staticmethod
    def _openssl_aes_256_ctr(key: bytes, iv: bytes, data: bytes, encrypt: bool) -> bytes:
        if not data:
            return b""
        ctx = _LIBCRYPTO.EVP_CIPHER_CTX_new()
        if not ctx:
            raise RuntimeError("Failed to allocate OpenSSL EVP_CIPHER_CTX.")
        try:
            cipher = _LIBCRYPTO.EVP_aes_256_ctr()
            init_fn = _LIBCRYPTO.EVP_EncryptInit_ex if encrypt else _LIBCRYPTO.EVP_DecryptInit_ex
            upd_fn = _LIBCRYPTO.EVP_EncryptUpdate if encrypt else _LIBCRYPTO.EVP_DecryptUpdate
            fin_fn = _LIBCRYPTO.EVP_EncryptFinal_ex if encrypt else _LIBCRYPTO.EVP_DecryptFinal_ex

            if init_fn(ctx, cipher, None, key, iv) != 1:
                raise RuntimeError("OpenSSL EVP_CipherInit_ex failed.")

            out_buf = ctypes.create_string_buffer(len(data) + 16)
            out_len = ctypes.c_int(0)
            if upd_fn(ctx, out_buf, ctypes.byref(out_len), data, len(data)) != 1:
                raise RuntimeError("OpenSSL EVP_CipherUpdate failed.")

            fin_buf = ctypes.create_string_buffer(16)
            fin_len = ctypes.c_int(0)
            if fin_fn(ctx, fin_buf, ctypes.byref(fin_len)) != 1:
                raise RuntimeError("OpenSSL EVP_CipherFinal_ex failed.")

            return out_buf.raw[: out_len.value] + fin_buf.raw[: fin_len.value]
        finally:
            _LIBCRYPTO.EVP_CIPHER_CTX_free(ctx)

    @classmethod
    def encrypt(cls, key: bytes, plaintext: Union[str, bytes]) -> bytes:
        cls._validate_key(key)
        key_bytes = bytes(key)
        pt = _to_bytes(plaintext)

        if _LIBCRYPTO is not None:
            iv = os.urandom(cls.IV_BYTES)
            return iv + cls._openssl_aes_256_ctr(key_bytes, iv, pt, encrypt=True)

        if HAS_CRYPTOGRAPHY:
            iv = os.urandom(cls.IV_BYTES)
            cipher = Cipher(algorithms.AES(key_bytes), modes.CTR(iv))
            encryptor = cipher.encryptor()
            return iv + encryptor.update(pt) + encryptor.finalize()

        if HAS_PYCRYPTODOME:
            iv = os.urandom(cls.IV_BYTES)
            cipher = PyCryptoAES.new(
                key_bytes, PyCryptoAES.MODE_CTR, nonce=b"", initial_value=iv
            )
            return iv + cipher.encrypt(pt)

        sym = SymmetricCryptoAbstraction(key_bytes)
        ct = sym.encrypt(pt)
        return ct.encode("utf-8") if isinstance(ct, str) else ct

    @classmethod
    def decrypt(cls, key: bytes, ct_ske: bytes) -> Optional[bytes]:
        cls._validate_key(key)
        if not isinstance(ct_ske, (bytes, bytearray)) or len(ct_ske) < cls.IV_BYTES:
            return None
        key_bytes = bytes(key)

        if _LIBCRYPTO is not None:
            iv = bytes(ct_ske[: cls.IV_BYTES])
            body = bytes(ct_ske[cls.IV_BYTES :])
            return cls._openssl_aes_256_ctr(key_bytes, iv, body, encrypt=False)

        if HAS_CRYPTOGRAPHY:
            iv = bytes(ct_ske[: cls.IV_BYTES])
            body = bytes(ct_ske[cls.IV_BYTES :])
            cipher = Cipher(algorithms.AES(key_bytes), modes.CTR(iv))
            decryptor = cipher.decryptor()
            return decryptor.update(body) + decryptor.finalize()

        if HAS_PYCRYPTODOME:
            iv = bytes(ct_ske[: cls.IV_BYTES])
            body = bytes(ct_ske[cls.IV_BYTES :])
            cipher = PyCryptoAES.new(
                key_bytes, PyCryptoAES.MODE_CTR, nonce=b"", initial_value=iv
            )
            return cipher.decrypt(body)

        sym = SymmetricCryptoAbstraction(key_bytes)
        pt = sym.decrypt(bytes(ct_ske))
        return pt.encode("utf-8") if isinstance(pt, str) else pt


# ==============================================================================
# Unit Tests
# ==============================================================================
def run_unit_tests() -> None:
    print("=== Cryptographic Primitives Unit Tests (lambda = 128 bits, BN254) ===")
    group = PairingGroup("BN254")

    # 1. H_id (HF) & TCR Hash (TF) Tests
    s_tf1 = TCRHash.setup()
    s_tf2 = TCRHash.setup()
    assert len(s_tf1) == LAMBDA_BYTES, f"TF seed length mismatch: {len(s_tf1)}"

    id_out1 = H_id(b"recipient_alice", b"domain_1")
    id_out2 = H_id(b"recipient_alice", b"domain_1")
    tf_out1 = TF(s_tf1, b"recipient_alice", b"domain_1")
    tf_out2 = TF(s_tf1, b"recipient_alice", b"domain_1")
    tf_diff_seed = TF(s_tf2, b"recipient_alice", b"domain_1")

    assert len(id_out1) == TWO_LAMBDA_BYTES, f"H_id length mismatch: {len(id_out1)}"
    assert len(tf_out1) == LAMBDA_BYTES, f"TF length mismatch: {len(tf_out1)}"
    assert id_out1 == id_out2, "H_id must be deterministic"
    assert tf_out1 == tf_out2, "TF must be deterministic for fixed seed"
    assert tf_out1 != tf_diff_seed, "TF must change with public seed s_tf"
    assert id_out1[:LAMBDA_BYTES] != tf_out1, "Domain separation failed between H_id and TF"
    assert H_id(b"ab", b"c") != H_id(b"a", b"bc"), "Length-prefix packing failed to prevent ambiguity"
    print("[PASS] 1. H_id (256-bit), TF (128-bit TCR with 128-bit seed), and ambiguity resistance.")

    # 2. Randomness Extractor (Ext) Tests
    seed1 = RandomnessExtractor.setup()
    seed2 = RandomnessExtractor.setup()
    assert len(seed1) == TWO_LAMBDA_BYTES, f"Ext seed length mismatch: {len(seed1)}"

    k1 = group.random(GT)
    k2 = group.random(GT)
    ext_key1 = RandomnessExtractor.extract(group, seed1, k1)
    ext_key1_dup = RandomnessExtractor.extract(group, seed1, k1)
    ext_key2 = RandomnessExtractor.extract(group, seed1, k2)
    ext_key_diff_seed = RandomnessExtractor.extract(group, seed2, k1)

    assert len(ext_key1) == LAMBDA_BYTES, f"Extracted key length mismatch: {len(ext_key1)}"
    assert ext_key1 == ext_key1_dup, "Ext must be deterministic for same (seed, K)"
    assert ext_key1 != ext_key2, "Ext must produce distinct outputs for distinct K"
    assert ext_key1 != ext_key_diff_seed, "Ext must produce distinct outputs for distinct seeds"
    print("[PASS] 2. RandomnessExtractor (Ext) seed (256-bit) & output (128-bit) verified.")

    # 3. PRF Tests
    prf_out1 = PRF(ext_key1, b"ct_header", b"ske_key_context")
    prf_out1_dup = PRF(ext_key1, b"ct_header", b"ske_key_context")
    prf_out_diff_msg = PRF(ext_key1, b"ct_header", b"other_context")
    prf_out_diff_key = PRF(ext_key2, b"ct_header", b"ske_key_context")

    assert len(prf_out1) == TWO_LAMBDA_BYTES, f"PRF output length mismatch: {len(prf_out1)}"
    assert prf_out1 == prf_out1_dup, "PRF must be deterministic"
    assert prf_out1 != prf_out_diff_msg, "PRF must change with input"
    assert prf_out1 != prf_out_diff_key, "PRF must change with key"

    try:
        PRF(b"short_key", b"data")
        raise AssertionError("PRF should reject invalid key length")
    except ValueError:
        pass
    print("[PASS] 3. PRF (128-bit key -> 256-bit output) & key validation verified.")

    # 4. SKE (IND-CPA AES-256-CTR) Tests
    ske_key = prf_out1
    plaintext = b"Confidential payload for VOBE batch item #1"
    ct_ske1 = SKE.encrypt(ske_key, plaintext)
    ct_ske2 = SKE.encrypt(ske_key, plaintext)
    recovered = SKE.decrypt(ske_key, ct_ske1)

    assert len(ct_ske1) == SKE.IV_BYTES + len(plaintext), "AES-256-CTR ciphertext length mismatch"
    assert ct_ske1 != ct_ske2, "AES-256-CTR must use fresh random IV per encryption"
    assert recovered == plaintext, "SKE decryption failed to recover original plaintext"
    assert SKE.decrypt(prf_out_diff_key, ct_ske1) != plaintext, "Wrong key must not recover plaintext"

    try:
        SKE.encrypt(b"short_16b_key___", plaintext)
        raise AssertionError("SKE should reject non-256-bit key")
    except ValueError:
        pass
    print("[PASS] 4. SKE (IND-CPA AES-256-CTR, 256-bit key) round-trip & randomized IV verified.")


if __name__ == "__main__":
    run_unit_tests()
