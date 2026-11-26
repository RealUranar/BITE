// gtoint - basis-set file I/O (Gaussian94 / .gbs) and element tables.
#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtoint/basis.hpp"
#include "gtoint/ecp.hpp"

namespace gtoint {

inline constexpr double bohr_per_angstrom = 1.8897261246257702;

struct Atom {
  int Z;
  std::array<double, 3> position;  ///< bohr
};

/// One shell of an element as stored in a basis-set file (no centre yet).
/// Coefficients refer to normalised primitives (standard basis-set-file convention).
struct ElementShell {
  int l = 0;
  std::vector<double> exponents;
  std::vector<double> coefficients;  ///< ncontr*nprim, coefficients[k*nprim + p]
  int ncontr = 1;
};

/// element -> shells, as read from a file.
class BasisSet {
 public:
  bool has_element(int Z) const;
  /// Throws std::out_of_range if the element is absent.
  std::span<const ElementShell> shells(int Z) const;
  void set_element(int Z, std::vector<ElementShell> shells);
  std::vector<int> elements() const;  ///< ascending
  const std::string& name() const { return name_; }
  void set_name(std::string n) { name_ = std::move(n); }

 private:
  std::map<int, std::vector<ElementShell>> data_;
  std::string name_;
};

/// Parse Gaussian94 / Basis Set Exchange "gaussian94" text. Supports '!' comments, blank lines,
/// '****' separators, "Sym [Sym...] 0" element lines, shell lines "TYPE nprim [scale]" with TYPE in
/// S P D F G H I K L M N (l = 0..10) or SP; Fortran 'D' exponents; scale factors (exponents multiplied by
/// scale^2). The letter L is decided by the primitive lines of its shell, not by the letter alone:
///   * "SP n" (what the Basis Set Exchange writes for an s+p shell) and "L n" whose primitive lines have
///     THREE columns (exponent, s coefficient, p coefficient: the original Gaussian meaning of L) both give an
///     s shell and a p shell sharing the exponents;
///   * "L n" with TWO columns is the single shell l = 8: the letters follow the Basis Set Exchange sequence
///     S P D F G H I K L M N (J is skipped), in which L = 8. The BSE writes s+p shells as "SP", never as L,
///     so the two readings cannot clash in a BSE file.
/// All primitive lines of one L shell must have the same column count (else std::runtime_error).
/// ECP sections ("SYM-ECP lmax ncore" and its blocks, see parse_gaussian94_ecp) are skipped.
/// Throws std::runtime_error with the line number on malformed input.
BasisSet parse_gaussian94(std::string_view text);
/// Reads the file and parses it; the basis name is the file stem. Throws std::runtime_error.
BasisSet load_gaussian94(const std::filesystem::path& file);

/// Shells in atom order (all shells of atom 0, then atom 1, ...), Shell::atom = atom index.
/// Throws std::out_of_range if an element is missing from the basis set.
Basis make_basis(std::span<const Atom> atoms, const BasisSet& set, Angular angular,
                 Normalization norm = Normalization::Unit);

// ---- effective core potentials (gtoint/ecp.hpp) ---------------------------------------------------------

/// element -> ECP, as read from a file.
class EcpSet {
 public:
  bool has_element(int Z) const;
  /// Throws std::out_of_range if the element has no ECP.
  const EcpPotential& potential(int Z) const;
  void set_element(int Z, EcpPotential p);
  std::vector<int> elements() const;  ///< ascending
  const std::string& name() const { return name_; }
  void set_name(std::string n) { name_ = std::move(n); }

 private:
  std::map<int, EcpPotential> data_;
  std::string name_;
};

/// Parse the ECP sections of Gaussian94 text as written by the Basis Set Exchange; every other line (the basis
/// section, element lines "SYM 0", '****') is ignored, so a combined basis + ECP file can be given to both
/// parse_gaussian94 and this function. An ECP section is
///     SYM-ECP  lmax  ncore            (header: first token = element symbol + "-ECP", case-insensitive)
///     <L>-ul potential                 (lmax + 1 blocks: first U_L, then l = 0 .. lmax-1; the first letter of the
///       nterms                          title must be the shell letter of that l: s p d f g h ...)
///     power  exponent  coefficient     (nterms lines; power n in r^(n-2) must be 0, 1 or 2)
/// '!' starts a comment; Fortran 'D' exponents are accepted. Throws std::runtime_error with the line number on
/// malformed input (unknown element, bad counts, wrong number of columns, bad numbers, exponent <= 0, missing
/// lines, a title letter that does not match).
EcpSet parse_gaussian94_ecp(std::string_view text);
/// Reads the file and parses it; the name is the file stem. Throws std::runtime_error.
EcpSet load_gaussian94_ecp(const std::filesystem::path& file);

/// One EcpCenter per atom whose element has an ECP (atoms without one get none), in atom order,
/// EcpCenter::atom = atom index, position = atom position.
std::vector<EcpCenter> make_ecp(std::span<const Atom> atoms, const EcpSet& set);

/// Case-insensitive symbol H..Og -> Z. Throws std::invalid_argument on unknown symbols.
int atomic_number(std::string_view symbol);
/// Z (1..118) -> symbol. Throws std::out_of_range otherwise.
std::string_view element_symbol(int Z);

}  // namespace gtoint
