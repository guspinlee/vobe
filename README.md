# VOBE: Verifiable Outsourced Batched Encryption

Reference implementation and benchmarking suite for Verifiable Outsourced Batched Encryption (VOBE) and its underlying Outsourced Batched Identity-Based Encryption (O-BIBE) over the BN254 asymmetric pairing-friendly curve.

## Overview

This repository provides implementations designed to evaluate computational latency, multi-core scalability, and communication overhead across batch sizes $B \in \{1, 8, 16, 32, 64\}$.

### Cryptographic Building Blocks
* Pairing Group: BN254 (Type-3 asymmetric pairing e: G_1 \times G_2 \to G_T, \lambda = 128-bit security level) via `charm-crypto` (`libpbc` / `libgmp`).

## Repository Structure
.
+- primitives.py        # Cryptographic primitives
+- primitives_bench.py  $ Sequenctial primitives speedup benchmark
+- ots.py               # SchnorrOTS and SchnorrOTS_PreComp scheme
+- obibe.py             # O-BIBE scheme and correctness check
+- obibe_bench.py       $ Sequenctial O-BIBE speedup benchmark
+- vobe.py              # VOBE scheme and correctness check
+- vobe_bench.py        # Sequential VOBE speedup benchmark
+- vobe_parall.py       # Multi-core parallel VOBE speedup benchmark 
+- calc_comm_size.py    # Communication overhead calculation
+- comm_bench.py        # Serialized Communication overhead measurement

