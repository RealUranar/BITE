// bite - stored four-centre integrals for repeated Coulomb / exchange builds.
//
// For small molecules on which many Fock builds use the same integrals (SCF, wavefunction fitting):
// StoredJK computes the unique (ab|cd) once and contracts them per call with the SAME semantics as
// build_jk (bite/fock.hpp):
//   J[d][mu][nu] = sum_{la si} (mu nu|la si) D[d][la][si]
//   K[d][mu][nu] = sum_{la si} (mu la|nu si) D[d][la][si]
// ndens densities per call (row-major nbf x nbf, one after another), J or K null = not computed, D
// symmetrised to (D + D^T)/2 unless ExecOptions::nonsymmetric_k (K of D as passed, see fock.hpp). J and K
// are exactly symmetric where build_jk's are; results are BIT-IDENTICAL for every thread count.
// Agreement with build_jk for the same options: about 1e-15 relative (the same quartets enter, summed in a
// different order).
//
// FIXED AT BUILD TIME: the basis, ExecOptions::omega and the storage threshold tau_b =
// ExecOptions::screening.threshold (0 if screening is off). Per call: nthreads, nonsymmetric_k,
// buffer_bytes and the contraction screening (below); the omega of the contraction options is IGNORED.
//
// STORAGE. Shell pairs (I >= J) are kept if Q_IJ * max Q >= tau_b and sorted by decreasing Schwarz factor
// Q_IJ = sqrt(max (ab|ab)); the quartet blocks (P|Q), P >= Q in that order, with Q_P Q_Q >= tau_b (the
// rigorous criterion of coulomb_4c / build_jk; for sorted pairs these are a prefix 0 .. nq(P)-1 of each bra
// row) are stored as full shell blocks [a][b][c][d], doubles, one per unique shell quartet (8-fold
// permutational symmetry on the shell level; diagonal shell blocks hold their few duplicates). Size:
//     bytes = 8 * sum_P f_P * (f_0 + ... + f_{nq(P)-1})  +  40 * npair + 16,     f_P = nfunc(I) nfunc(J)
// (index part: shell pair, Q, nq, row offset, prefix sum per kept pair). Without screening this is
//     8 * (S^2 + sum_P f_P^2) / 2 + index,   S = sum_P f_P ~ nbf^2 / 2,   i.e. about nbf^4 bytes (nbf^4/8
// doubles); measured: water cc-pVTZ (58 functions) 12 979 056 bytes, benzene def2-SVP (114) 174 481 672.
// Screening lowers it for spatially extended systems (dropped pairs / quartets).
//
// DIFFERENCE-DENSITY SKIPPING (on by default; ExecOptions::screening of the contraction call, threshold
// tau). Exactly as build_jk's density-weighted screening: a stored quartet is skipped if
//     Q_P Q_Q * min(1, w) < tau,  w = max |D| over the shell blocks the quartet touches (J: ab, cd;
//                                     K: ac, ad, bc, bd; over all densities of the call)
// so a small difference density dD skips most quartets. Every skipped (or not stored) term of the sums
// above is below max(tau, tau_b) * max(1, max|D|) in magnitude, hence for every element
//     |J - J_exact|, |K - K_exact|  <  nbf^2 * max(tau, tau_b) * max(1, max|D|).
// A density that is exactly zero gives exactly zero J and K. Screening::off() at contraction time uses
// every stored quartet (exact up to the storage threshold tau_b; exact if the object was built with
// Screening::off()).
//
// FILE FORMAT (save / load, native binary, little or big endian as written):
//   "BITEJK" + two zero bytes | u32 version | u32 0x01020304 (endianness) | u32 sizeof(double), sizeof(size_t)
//   | u64 length + basis fingerprint (angular type, normalisation, per shell: l, ncontr, nprim, centre,
//     exponents, coefficients as given; the atom index is not part of it) | f64 omega | f64 tau_b
//   | u64 nbf, npair, nvalues | payload (pairs, Q, nq, values) | u64 checksum of everything before it.
// load() accepts a file only if every header field equals what the given basis and options give and the
// checksum and length match. save() writes "<path>.tmp" and renames it, so an interrupted save never
// leaves a complete-looking file under <path>.
//
// STREAMING (open_streaming / create_streaming). For a tensor larger than the memory budget the values stay
// in the file and each contract() reads them back, in windows of whole shell-quartet blocks in file order
// (= the order of the in-memory contraction), at most buffer_bytes in memory at once. Quartets that the
// difference-density screening skips are not read. Same accumulation order, so the same bits as in memory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

class StoredJK {
 public:
  /// Exact bytes the object will hold (stored integrals + index; what bytes() returns after create /
  /// load). Computes only the Schwarz factors (one (ab|ab) block per shell pair), no quartet.
  static std::size_t bytes_needed(const Basis& orb, const ExecOptions& opt = {});

  /// Computes and stores the integrals. Returns std::nullopt WITHOUT allocating the storage (and without
  /// computing any quartet) if bytes_needed(orb, opt) > budget_bytes; *reason (if given) says why.
  /// Other failures throw (std::bad_alloc if the system cannot provide memory within the budget).
  static std::optional<StoredJK> create(const Basis& orb, const ExecOptions& opt, std::size_t budget_bytes,
                                        std::string* reason = nullptr);

  /// J and/or K for ndens densities (D: ndens * nbf^2 doubles; J / K, if not null, receive ndens * nbf^2
  /// doubles, overwritten). See the header comment for the semantics and the screening.
  void contract(std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt = {}) const;

  /// Writes the object to `path` (via "<path>.tmp" and a rename). Throws std::runtime_error on I/O failure.
  void save(const std::filesystem::path& path) const;

  /// Reads a file written by save(). Returns std::nullopt with *reason (if given) if the file is missing,
  /// truncated, corrupted (checksum), written on an incompatible platform or for another basis / omega /
  /// threshold than (orb, opt), or if it would exceed budget_bytes (checked before the payload is allocated).
  static std::optional<StoredJK> load(const std::filesystem::path& path, const Basis& orb, const ExecOptions& opt,
                                      std::size_t budget_bytes, std::string* reason = nullptr);

  /// Like load(), but the stored values stay in `path` and every contract() reads them back from it, holding
  /// at most buffer_bytes of them in memory at once (spread over the threads; fewer threads read if the
  /// buffer is small). Results are BIT-IDENTICAL to the in-memory object. The whole file is read once here
  /// to verify the checksum. Returns std::nullopt with *reason for every file load() rejects and if
  /// buffer_bytes is smaller than the largest single shell-quartet block (the reason gives that size).
  /// The file must not change while the object exists; contract() throws std::runtime_error on a read error.
  static std::optional<StoredJK> open_streaming(const std::filesystem::path& path, const Basis& orb,
                                                const ExecOptions& opt, std::size_t buffer_bytes,
                                                std::string* reason = nullptr);

  /// Smallest buffer_bytes open_streaming / create_streaming accept: the bytes of the largest shell-quartet
  /// block. Computes only the Schwarz factors, like bytes_needed.
  static std::size_t min_stream_buffer_bytes(const Basis& orb, const ExecOptions& opt = {});

  /// create() + save() + open_streaming() without ever holding the tensor: computes the quartets in windows
  /// of at most buffer_bytes and writes them to `path` (via "<path>.tmp" and a rename; the file equals
  /// save()'s byte for byte), so a tensor larger than RAM can be built. std::nullopt with *reason if
  /// buffer_bytes is smaller than the largest shell-quartet block; throws std::runtime_error on I/O failure.
  static std::optional<StoredJK> create_streaming(const std::filesystem::path& path, const Basis& orb,
                                                  const ExecOptions& opt, std::size_t buffer_bytes,
                                                  std::string* reason = nullptr);

  /// Bytes held in RAM: stored integrals + index; for a streaming object the index only (each contract()
  /// adds at most its buffer_bytes).
  std::size_t bytes() const noexcept;
  std::size_t nbf() const noexcept;
  bool streaming() const noexcept;  ///< opened with open_streaming / create_streaming
  /// Largest number of stored-value bytes held at once during the last contract() of a streaming object
  /// (<= buffer_bytes; 0 for an in-memory object). Meaningless if contract() runs concurrently on one object.
  std::size_t peak_buffer_bytes() const noexcept;

  StoredJK(StoredJK&&) noexcept;
  StoredJK& operator=(StoredJK&&) noexcept;
  ~StoredJK();

  struct Impl;  ///< implementation detail (opaque)

 private:
  explicit StoredJK(std::unique_ptr<Impl> p);
  static std::optional<StoredJK> open_file(const std::filesystem::path& path, const Basis& orb, const ExecOptions& opt,
                                           std::size_t bytes, bool stream, std::string* reason);
  std::unique_ptr<Impl> p_;
};

}  // namespace bite
