#include "gtoint/basis_io.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace gtoint {

namespace {

constexpr std::array<std::string_view, 118> kSymbols = {
    "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",
    "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
    "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re",
    "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db",
    "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};

[[noreturn]] void fail(int line, const std::string& msg) {
  throw std::runtime_error("gaussian94 parse error, line " + std::to_string(line) + ": " + msg);
}

std::string upper(std::string_view s) {
  std::string r(s);
  for (auto& c : r) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return r;
}

int symbol_to_z(std::string_view s) {  // 0 if unknown
  const std::string u = upper(s);
  for (std::size_t i = 0; i < kSymbols.size(); ++i)
    if (upper(kSymbols[i]) == u) return static_cast<int>(i) + 1;
  return 0;
}

std::vector<std::string> tokenize(std::string_view line) {
  std::vector<std::string> t;
  std::size_t i = 0;
  while (i < line.size()) {
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    std::size_t j = i;
    while (j < line.size() && !std::isspace(static_cast<unsigned char>(line[j]))) ++j;
    if (j > i) t.emplace_back(line.substr(i, j - i));
    i = j;
  }
  return t;
}

bool parse_double(const std::string& tok, double& out) {
  std::string s = tok;
  for (auto& c : s)
    if (c == 'D' || c == 'd') c = 'E';
  if (s.empty()) return false;
  char* end = nullptr;
  out = std::strtod(s.c_str(), &end);
  return end == s.c_str() + s.size();
}

bool parse_int(const std::string& tok, int& out) {
  if (tok.empty()) return false;
  char* end = nullptr;
  const long v = std::strtol(tok.c_str(), &end, 10);
  if (end != tok.c_str() + tok.size()) return false;
  out = static_cast<int>(v);
  return true;
}

// Returns l for single-letter types, -1 for "SP", -2 for unknown. A bare "L" is returned as 8 and
// resolved by the caller from the number of columns.
int shell_type(const std::string& tok) {
  const std::string u = upper(tok);
  if (u == "SP") return -1;
  if (u.size() == 1) {
    constexpr std::string_view letters = "SPDFGHIKLMN";
    const auto p = letters.find(u[0]);
    if (p != std::string_view::npos) return static_cast<int>(p);
  }
  return -2;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
bool BasisSet::has_element(int Z) const { return data_.count(Z) != 0; }

std::span<const ElementShell> BasisSet::shells(int Z) const {
  const auto it = data_.find(Z);
  if (it == data_.end())
    throw std::out_of_range("BasisSet" + (name_.empty() ? std::string() : " '" + name_ + "'") +
                            ": no basis for element Z=" + std::to_string(Z));
  return it->second;
}

void BasisSet::set_element(int Z, std::vector<ElementShell> shells) {
  data_[Z] = std::move(shells);
}

std::vector<int> BasisSet::elements() const {
  std::vector<int> r;
  r.reserve(data_.size());
  for (const auto& kv : data_) r.push_back(kv.first);
  return r;
}

// ---------------------------------------------------------------------------------------------
BasisSet parse_gaussian94(std::string_view text) {
  BasisSet result;
  std::vector<int> current;                // elements of the open block
  std::vector<ElementShell> shells;        // shells of the open block
  bool open_shell = false;
  int shell_line = 0;
  int type = 0;                            // -1 SP, else l; 8 may be bare L (see below)
  bool bare_l = false;
  int nprim = 0, got = 0;
  double scale = 1.0;
  ElementShell s1, s2;                     // s1 main (or s of SP), s2 p of SP

  auto commit = [&]() {
    for (int z : current) result.set_element(z, shells);
    current.clear();
    shells.clear();
  };

  int lineno = 0;
  std::size_t pos = 0;
  while (pos <= text.size()) {
    std::size_t eol = text.find('\n', pos);
    if (eol == std::string_view::npos) eol = text.size();
    std::string_view line = text.substr(pos, eol - pos);
    pos = eol + 1;
    ++lineno;
    if (const auto c = line.find('!'); c != std::string_view::npos) line = line.substr(0, c);
    const auto tok = tokenize(line);
    if (tok.empty()) continue;

    if (open_shell) {  // primitive row
      const bool sp = (type == -1);
      std::size_t want = sp ? 3 : 2;
      if (bare_l && got == 0) {
        if (tok.size() == 3) { type = -1; want = 3; }
        else if (tok.size() == 2) { type = 8; want = 2; }
        else fail(lineno, "bare 'L' shell needs 2 or 3 columns");
      }
      const bool is_sp = (type == -1);
      if (tok.size() != want && !(bare_l && got == 0))
        fail(lineno, "expected " + std::to_string(want) + " columns in primitive line, got " +
                         std::to_string(tok.size()));
      if (bare_l && got > 0 && tok.size() != (is_sp ? 3u : 2u))
        fail(lineno, "inconsistent column count in 'L' shell");
      double v[3];
      for (std::size_t i = 0; i < tok.size(); ++i)
        if (!parse_double(tok[i], v[i])) fail(lineno, "invalid number '" + tok[i] + "'");
      if (v[0] <= 0.0) fail(lineno, "exponent must be positive");
      s1.exponents.push_back(v[0] * scale * scale);
      s1.coefficients.push_back(v[1]);
      if (is_sp) {
        s2.exponents.push_back(v[0] * scale * scale);
        s2.coefficients.push_back(v[2]);
      }
      if (++got == nprim) {
        if (is_sp) {
          s1.l = 0;
          s2.l = 1;
          shells.push_back(std::move(s1));
          shells.push_back(std::move(s2));
        } else {
          s1.l = type;
          shells.push_back(std::move(s1));
        }
        s1 = ElementShell{};
        s2 = ElementShell{};
        open_shell = false;
      }
      continue;
    }

    if (tok.size() == 1 && tok[0].find_first_not_of('*') == std::string::npos && tok[0].size() >= 4) {
      if (current.empty()) fail(lineno, "'****' without an element");
      commit();
      continue;
    }

    // element line: symbols followed by "0"
    int zero = 0;
    if (tok.size() >= 2 && parse_int(tok.back(), zero) && zero == 0) {
      std::vector<int> zs;
      bool ok = true;
      for (std::size_t i = 0; i + 1 < tok.size(); ++i) {
        const int z = symbol_to_z(tok[i]);
        if (z == 0) { ok = false; break; }
        zs.push_back(z);
      }
      if (ok) {
        if (!current.empty()) commit();  // tolerate a missing '****'
        current = zs;
        continue;
      }
    }

    // shell line
    if (current.empty()) fail(lineno, "shell line before any element line: '" + tok[0] + "'");
    const int t = shell_type(tok[0]);
    if (t == -2) fail(lineno, "unknown shell type or element symbol '" + tok[0] + "'");
    if (tok.size() < 2 || tok.size() > 3) fail(lineno, "shell line must be 'TYPE nprim [scale]'");
    if (!parse_int(tok[1], nprim) || nprim < 1) fail(lineno, "invalid primitive count '" + tok[1] + "'");
    scale = 1.0;
    if (tok.size() == 3 && (!parse_double(tok[2], scale) || scale <= 0.0))
      fail(lineno, "invalid scale factor '" + tok[2] + "'");
    type = t;
    bare_l = (upper(tok[0]) == "L");
    got = 0;
    shell_line = lineno;
    open_shell = true;
    s1 = ElementShell{};
    s2 = ElementShell{};
  }
  if (open_shell) fail(shell_line, "shell has fewer primitive lines than declared");
  if (!current.empty()) commit();
  return result;
}

BasisSet load_gaussian94(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open basis file: " + file.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  BasisSet b;
  try {
    b = parse_gaussian94(ss.str());
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(file.string() + ": " + e.what());
  }
  b.set_name(file.stem().string());
  return b;
}

// ---------------------------------------------------------------------------------------------
Basis make_basis(std::span<const Atom> atoms, const BasisSet& set, Angular angular,
                 Normalization norm) {
  std::vector<Shell> out;
  for (std::size_t i = 0; i < atoms.size(); ++i) {
    for (const auto& es : set.shells(atoms[i].Z)) {
      Shell s;
      s.l = es.l;
      s.center = atoms[i].position;
      s.exponents = es.exponents;
      s.coefficients = es.coefficients;
      s.ncontr = es.ncontr;
      s.atom = static_cast<int>(i);
      out.push_back(std::move(s));
    }
  }
  return Basis(std::move(out), angular, norm);
}

int atomic_number(std::string_view symbol) {
  const int z = symbol_to_z(symbol);
  if (z == 0) throw std::invalid_argument("unknown element symbol '" + std::string(symbol) + "'");
  return z;
}

std::string_view element_symbol(int Z) {
  if (Z < 1 || Z > 118) throw std::out_of_range("element_symbol: Z out of range " + std::to_string(Z));
  return kSymbols[static_cast<std::size_t>(Z) - 1];
}

}  // namespace gtoint
