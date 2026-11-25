// gtoint - basis-set file I/O (Gaussian94 / .gbs) and element tables.
#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gtoint/basis.hpp"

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
/// S P D F G H I K L M N (l = 0..10) or SP; SP (and a bare L with three columns) is split into an
/// s and a p shell; Fortran 'D' exponents; scale factors (exponents multiplied by scale^2).
/// Throws std::runtime_error with the line number on malformed input.
BasisSet parse_gaussian94(std::string_view text);
/// Reads the file and parses it; the basis name is the file stem. Throws std::runtime_error.
BasisSet load_gaussian94(const std::filesystem::path& file);

/// Shells in atom order (all shells of atom 0, then atom 1, ...), Shell::atom = atom index.
/// Throws std::out_of_range if an element is missing from the basis set.
Basis make_basis(std::span<const Atom> atoms, const BasisSet& set, Angular angular,
                 Normalization norm = Normalization::Unit);

/// Case-insensitive symbol H..Og -> Z. Throws std::invalid_argument on unknown symbols.
int atomic_number(std::string_view symbol);
/// Z (1..118) -> symbol. Throws std::out_of_range otherwise.
std::string_view element_symbol(int Z);

}  // namespace gtoint
