// Golden-data I/O and recomputation (header-only), shared by the generator (reference/refgen) and
// the golden tests (tests/golden). Does NOT depend on libcint.
//
// Data format
//   * one NumPy .npy v1.0 file per array (little-endian '<f8' float64 or '<i8' int64, C order), so
//     every array can be inspected with numpy.load;
//   * one text manifest `manifest.txt` ("[dataset]" blocks of `key = value` lines), see Dataset.
//
// Data-set kinds (Dataset::storage)
//   full     values = complete tensor of the shape in the manifest (computed with the drivers).
//   sampled  values[k] = element index[k] (flat, row-major index into the full tensor of `shape`)
//            of a 1e / 3c / 4c tensor (computed from Engine shell blocks).
//   blocks   random-shell blocks: `shells` holds the packed shell parameters of every block,
//            `classes` the angular momenta; index is an int64 array [nsamples][2] of
//            (block number, flat element index inside the block), values[k] its value.
// Tolerance (Dataset::tol_mode)
//   elementwise  |ours - ref| <= tol_abs + tol_rel * |ref|
//   blockmax     |ours - ref| <= tol_abs + tol_rel * scale, scale = max |block| of the shell block that
//                holds the element (stored in the `scale` array, parallel to values).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtoint/gtoint.hpp"

static_assert(std::endian::native == std::endian::little, "golden_io assumes a little-endian host");

namespace gtoint::testing::golden {

namespace fs = std::filesystem;

// ============================================================================ .npy I/O
inline void write_npy_raw(const fs::path& p, const char* descr, const void* data, std::size_t nbytes,
                          const std::vector<std::size_t>& shape) {
  std::string shp = "(";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    shp += std::to_string(shape[i]);
    if (shape.size() == 1) shp += ",";
    else if (i + 1 < shape.size()) shp += ", ";
  }
  shp += ")";
  std::string hdr = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + shp + ", }";
  const std::size_t total = 10 + hdr.size() + 1;
  hdr.append((64 - total % 64) % 64, ' ');
  hdr += '\n';
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  if (!f) throw std::runtime_error("cannot write " + p.string());
  const char magic[8] = {char(0x93), 'N', 'U', 'M', 'P', 'Y', 1, 0};
  f.write(magic, 8);
  const std::uint16_t hl = static_cast<std::uint16_t>(hdr.size());
  const char hb[2] = {char(hl & 0xff), char(hl >> 8)};
  f.write(hb, 2);
  f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  f.write(static_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
  if (!f) throw std::runtime_error("write failed: " + p.string());
}

inline void write_npy(const fs::path& p, const std::vector<double>& v, const std::vector<std::size_t>& shape) {
  write_npy_raw(p, "<f8", v.data(), v.size() * sizeof(double), shape);
}
inline void write_npy(const fs::path& p, const std::vector<std::int64_t>& v, const std::vector<std::size_t>& shape) {
  write_npy_raw(p, "<i8", v.data(), v.size() * sizeof(std::int64_t), shape);
}

namespace detail {
// Reads header; returns (descr, shape, data offset)
struct NpyHeader {
  std::string descr;
  std::vector<std::size_t> shape;
  std::size_t data_offset = 0;
};
inline std::vector<char> slurp(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
inline NpyHeader parse_npy_header(const std::vector<char>& b, const fs::path& p) {
  if (b.size() < 10 || static_cast<unsigned char>(b[0]) != 0x93 || std::memcmp(&b[1], "NUMPY", 5) != 0)
    throw std::runtime_error("not an .npy file: " + p.string());
  std::size_t hl = 0, off = 0;
  if (b[6] == 1) { hl = static_cast<unsigned char>(b[8]) | (static_cast<unsigned char>(b[9]) << 8); off = 10; }
  else if (b[6] == 2) {
    for (int i = 0; i < 4; ++i) hl |= static_cast<std::size_t>(static_cast<unsigned char>(b[8 + i])) << (8 * i);
    off = 12;
  } else throw std::runtime_error("unsupported .npy version: " + p.string());
  if (b.size() < off + hl) throw std::runtime_error("truncated .npy header: " + p.string());
  const std::string h(b.begin() + static_cast<std::ptrdiff_t>(off), b.begin() + static_cast<std::ptrdiff_t>(off + hl));
  NpyHeader r;
  r.data_offset = off + hl;
  auto grab = [&](const std::string& key) {
    const auto k = h.find("'" + key + "'");
    if (k == std::string::npos) throw std::runtime_error("bad .npy header (" + key + "): " + p.string());
    return h.substr(k + key.size() + 2);
  };
  std::string d = grab("descr");
  const auto q1 = d.find('\''), q2 = d.find('\'', q1 + 1);
  r.descr = d.substr(q1 + 1, q2 - q1 - 1);
  if (grab("fortran_order").find("False") > 3) throw std::runtime_error("fortran-order .npy not supported");
  std::string s = grab("shape");
  const auto a = s.find('('), c = s.find(')');
  std::string inner = s.substr(a + 1, c - a - 1);
  std::stringstream ss(inner);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.find_first_of("0123456789") == std::string::npos) continue;
    r.shape.push_back(static_cast<std::size_t>(std::stoull(tok)));
  }
  return r;
}
template <class T>
std::vector<T> read_npy_t(const fs::path& p, const char* descr, std::vector<std::size_t>* shape) {
  const std::vector<char> b = slurp(p);
  const NpyHeader h = parse_npy_header(b, p);
  if (h.descr != descr) throw std::runtime_error(p.string() + ": expected dtype " + descr + ", found " + h.descr);
  std::size_t n = 1;
  for (std::size_t e : h.shape) n *= e;
  if (b.size() != h.data_offset + n * sizeof(T)) throw std::runtime_error("size mismatch in " + p.string());
  std::vector<T> v(n);
  if (n) std::memcpy(v.data(), b.data() + h.data_offset, n * sizeof(T));
  if (shape) *shape = h.shape;
  return v;
}
}  // namespace detail

inline std::vector<double> read_npy_f64(const fs::path& p, std::vector<std::size_t>* shape = nullptr) {
  return detail::read_npy_t<double>(p, "<f8", shape);
}
inline std::vector<std::int64_t> read_npy_i64(const fs::path& p, std::vector<std::size_t>* shape = nullptr) {
  return detail::read_npy_t<std::int64_t>(p, "<i8", shape);
}

// ============================================================================ manifest
struct Dataset {
  std::string name;
  std::string file;        ///< values (.npy float64), relative to the data dir
  std::string index_file;  ///< sampled / blocks: int64 indices ("" for full)
  std::string scale_file;  ///< blockmax tolerance: per-sample block max ("" otherwise)
  std::string shells_file; ///< blocks: packed shell parameters
  std::string molecule;
  std::vector<Atom> atoms;
  std::string basis;       ///< orbital basis set name (data/basis/<name>.gbs); "-" for blocks
  std::string aux = "-";   ///< auxiliary basis set name or "-"
  Angular angular = Angular::Spherical;
  std::string op;          ///< overlap kinetic nuclear dipole second_moment coulomb_2c coulomb_3c overlap_3c coulomb_4c
  double omega = 0.0;
  std::array<double, 3> origin{0, 0, 0};  ///< multipole origin
  std::string charges = "-";              ///< nuclear: "nuclei" (charges Z at the atoms)
  std::vector<std::size_t> shape;
  std::string storage;     ///< full | sampled | blocks
  std::string source;      ///< libcint | gtoint-self
  std::string tol_mode;    ///< elementwise | blockmax
  double tol_abs = 0.0, tol_rel = 0.0;
  std::size_t nsamples = 0;           ///< sampled / blocks: number of stored values
  std::size_t samples_per_block = 0;  ///< blocks
  std::vector<std::vector<int>> classes;  ///< blocks: angular momenta of each block's shells
  std::string gen_dev;                ///< informational: generation-time deviation gtoint vs libcint
  std::string note;
};

inline int arity_of(const std::string& op) {
  if (op == "coulomb_3c" || op == "overlap_3c") return 3;
  if (op == "coulomb_4c") return 4;
  return 2;
}
inline std::size_t ncomp_of(const std::string& op) {
  if (op == "dipole") return 3;
  if (op == "second_moment") return 6;
  return 1;
}

inline std::string fmt_g(double x) {
  char b[40];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}

inline std::string atoms_to_string(const std::vector<Atom>& a) {
  std::string s;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (i) s += " ; ";
    s += std::to_string(a[i].Z) + " " + fmt_g(a[i].position[0]) + " " + fmt_g(a[i].position[1]) + " " +
         fmt_g(a[i].position[2]);
  }
  return s;
}
inline std::vector<Atom> atoms_from_string(const std::string& s) {
  std::vector<Atom> v;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ';')) {
    std::stringstream ps(part);
    Atom a{};
    if (!(ps >> a.Z >> a.position[0] >> a.position[1] >> a.position[2]))
      throw std::runtime_error("bad atom entry in manifest: '" + part + "'");
    v.push_back(a);
  }
  return v;
}

inline std::string join_sizes(const std::vector<std::size_t>& v) {
  std::string s;
  for (std::size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return s;
}

inline std::string manifest_text(const std::vector<Dataset>& ds) {
  std::ostringstream o;
  o << "# gtoint golden-data manifest (written by gtoint_refgen; do not edit by hand)\n"
       "# Arrays are NumPy .npy v1 files next to this file (float64 values, int64 indices).\n"
       "# storage : full = complete tensor; sampled = elements `index` (flat, row-major) of the tensor of `shape`;\n"
       "#           blocks = random-shell blocks; index = (block, flat element inside the block) pairs, at most samples_per_block per block.\n"
       "# source  : libcint (independent reference, strict tolerance) | gtoint-self (regression values of the\n"
       "#           validated prototype: self-consistency, NOT independent; checked against libcint only loosely at\n"
       "#           generation time).\n"
       "# tol     : elementwise  |d| <= tol_abs + tol_rel*|ref|;  blockmax  |d| <= tol_abs + tol_rel*scale,\n"
       "#           scale = max|block| of the shell block holding the element (file `scale`).\n"
       "# units   : bohr (atoms, origin), exponents bohr^-2.  Operators: see include/gtoint/engine.hpp;\n"
       "#           dipole = <a|(r-O)|b> [x y z], second_moment = <a|(r-O)(r-O)|b> [xx xy xz yy yz zz],\n"
       "#           nuclear = -sum_C Z_C <a|1/|r-R_C||b>, omega>0 erf, omega<0 erfc range separation.\n"
       "format = 1\n"
       "ndatasets = " << ds.size() << "\n";
  for (const Dataset& d : ds) {
    o << "\n[dataset]\n";
    o << "name = " << d.name << "\n";
    o << "file = " << d.file << "\n";
    if (!d.index_file.empty()) o << "index = " << d.index_file << "\n";
    if (!d.scale_file.empty()) o << "scale = " << d.scale_file << "\n";
    if (!d.shells_file.empty()) o << "shells = " << d.shells_file << "\n";
    o << "molecule = " << d.molecule << "\n";
    if (!d.atoms.empty()) o << "atoms = " << atoms_to_string(d.atoms) << "\n";
    o << "basis = " << d.basis << "\n";
    o << "aux = " << d.aux << "\n";
    o << "angular = " << (d.angular == Angular::Spherical ? "spherical" : "cartesian") << "\n";
    o << "operator = " << d.op << "\n";
    o << "omega = " << fmt_g(d.omega) << "\n";
    o << "origin = " << fmt_g(d.origin[0]) << " " << fmt_g(d.origin[1]) << " " << fmt_g(d.origin[2]) << "\n";
    o << "charges = " << d.charges << "\n";
    o << "shape = " << join_sizes(d.shape) << "\n";
    o << "storage = " << d.storage << "\n";
    o << "source = " << d.source << "\n";
    o << "tol_mode = " << d.tol_mode << "\n";
    o << "tol_abs = " << fmt_g(d.tol_abs) << "\n";
    o << "tol_rel = " << fmt_g(d.tol_rel) << "\n";
    if (d.storage != "full") o << "nsamples = " << d.nsamples << "\n";
    if (d.storage == "blocks") {
      o << "samples_per_block = " << d.samples_per_block << "\n";
      std::string c;
      for (std::size_t i = 0; i < d.classes.size(); ++i) {
        if (i) c += " ; ";
        for (std::size_t k = 0; k < d.classes[i].size(); ++k) c += (k ? " " : "") + std::to_string(d.classes[i][k]);
      }
      o << "classes = " << c << "\n";
    }
    if (!d.gen_dev.empty()) o << "gen_dev = " << d.gen_dev << "\n";
    if (!d.note.empty()) o << "note = " << d.note << "\n";
  }
  return o.str();
}

inline std::string trim(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

inline std::vector<std::size_t> sizes_from_string(const std::string& s) {
  std::vector<std::size_t> v;
  std::stringstream ss(s);
  std::size_t x;
  while (ss >> x) v.push_back(x);
  return v;
}

inline std::vector<Dataset> parse_manifest(const std::string& text) {
  std::vector<Dataset> out;
  std::map<std::string, std::string>* cur = nullptr;
  std::vector<std::map<std::string, std::string>> raw;
  std::stringstream in(text);
  std::string line;
  int format = 0;
  while (std::getline(in, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    if (line == "[dataset]") { raw.emplace_back(); cur = &raw.back(); continue; }
    const auto eq = line.find('=');
    if (eq == std::string::npos) throw std::runtime_error("manifest: bad line '" + line + "'");
    const std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
    if (!cur) { if (k == "format") format = std::stoi(v); continue; }
    (*cur)[k] = v;
  }
  if (format != 1) throw std::runtime_error("manifest: unsupported format version");
  for (auto& m : raw) {
    auto get = [&](const char* k, bool required = true) -> std::string {
      auto it = m.find(k);
      if (it == m.end()) {
        if (required) throw std::runtime_error(std::string("manifest: missing key '") + k + "'");
        return "";
      }
      return it->second;
    };
    Dataset d;
    d.name = get("name");
    d.file = get("file");
    d.index_file = get("index", false);
    d.scale_file = get("scale", false);
    d.shells_file = get("shells", false);
    d.molecule = get("molecule");
    if (!get("atoms", false).empty()) d.atoms = atoms_from_string(get("atoms"));
    d.basis = get("basis");
    d.aux = get("aux");
    const std::string ang = get("angular");
    if (ang != "spherical" && ang != "cartesian") throw std::runtime_error("manifest: bad angular " + ang);
    d.angular = ang == "spherical" ? Angular::Spherical : Angular::Cartesian;
    d.op = get("operator");
    d.omega = std::stod(get("omega"));
    {
      std::stringstream ss(get("origin"));
      ss >> d.origin[0] >> d.origin[1] >> d.origin[2];
    }
    d.charges = get("charges");
    d.shape = sizes_from_string(get("shape"));
    d.storage = get("storage");
    d.source = get("source");
    d.tol_mode = get("tol_mode");
    d.tol_abs = std::stod(get("tol_abs"));
    d.tol_rel = std::stod(get("tol_rel"));
    if (d.storage != "full") d.nsamples = static_cast<std::size_t>(std::stoull(get("nsamples")));
    if (d.storage == "blocks") {
      d.samples_per_block = static_cast<std::size_t>(std::stoull(get("samples_per_block")));
      std::stringstream cs(get("classes"));
      std::string part;
      while (std::getline(cs, part, ';')) {
        std::stringstream ps(part);
        std::vector<int> c;
        int l;
        while (ps >> l) c.push_back(l);
        d.classes.push_back(c);
      }
    }
    d.gen_dev = get("gen_dev", false);
    d.note = get("note", false);
    out.push_back(std::move(d));
  }
  return out;
}

// ============================================================================ locations
inline fs::path source_dir() {
#ifdef GTOINT_SOURCE_DIR
  return fs::path(GTOINT_SOURCE_DIR);
#else
  return fs::path(".");
#endif
}
/// Golden data directory: $GTOINT_GOLDEN_DIR if set (negative controls, experiments), else <source>/data/golden.
inline fs::path golden_dir() {
  if (const char* e = std::getenv("GTOINT_GOLDEN_DIR"); e && *e) return fs::path(e);
  return source_dir() / "data" / "golden";
}
inline BasisSet load_basis_set(const std::string& name) {
  return load_gaussian94(source_dir() / "data" / "basis" / (name + ".gbs"));
}

inline std::vector<Dataset> read_manifest(const fs::path& dir) {
  const auto b = detail::slurp(dir / "manifest.txt");
  return parse_manifest(std::string(b.begin(), b.end()));
}

// ============================================================================ recomputation
/// Bases of a molecule-based data set (orb, optional aux) and the nuclear charges.
struct Setup {
  std::optional<Basis> orb, aux;
  std::vector<PointCharge> charges;
};
inline Setup make_setup(const Dataset& d) {
  Setup s;
  const BasisSet os = load_basis_set(d.basis);
  s.orb.emplace(make_basis(d.atoms, os, d.angular));
  if (d.aux != "-") {
    const BasisSet as = load_basis_set(d.aux);
    s.aux.emplace(make_basis(d.atoms, as, d.angular));
  }
  if (d.charges == "nuclei")
    for (const Atom& a : d.atoms) s.charges.push_back(PointCharge{double(a.Z), a.position});
  return s;
}

/// Full tensor with the whole-tensor drivers.
inline std::vector<double> compute_full(const Dataset& d, const Setup& s, int nthreads = 0) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = d.omega;
  const Basis& b = *s.orb;
  if (d.op == "overlap") return overlap(b, o);
  if (d.op == "kinetic") return kinetic(b, o);
  if (d.op == "nuclear") return nuclear(b, s.charges, o);
  if (d.op == "dipole") return multipole(b, d.origin, 1, o);
  if (d.op == "second_moment") return multipole(b, d.origin, 2, o);
  if (d.op == "coulomb_2c") return coulomb_2c(b, o);
  if (d.op == "coulomb_3c") return coulomb_3c(b, *s.aux, o);
  if (d.op == "overlap_3c") return overlap_3c(b, *s.aux, o);
  if (d.op == "coulomb_4c") return coulomb_4c(b, o);
  throw std::runtime_error("unknown operator " + d.op);
}

/// One shell block with the Engine, layout [comp][a][b]...
inline std::span<const double> eval_block(Engine& e, const Dataset& d, std::span<const PointCharge> q,
                                          const ShellView* s) {
  if (d.op == "overlap") return e.overlap(s[0], s[1]);
  if (d.op == "kinetic") return e.kinetic(s[0], s[1]);
  if (d.op == "nuclear") return e.nuclear(s[0], s[1], q);
  if (d.op == "coulomb_3c") return e.coulomb(s[0], s[1], s[2], d.omega);
  if (d.op == "overlap_3c") return e.overlap(s[0], s[1], s[2]);
  if (d.op == "coulomb_4c") return e.coulomb(s[0], s[1], s[2], s[3], d.omega);
  throw std::runtime_error("operator not supported for sampled data: " + d.op);
}

/// Samples grouped by shell block (sampled storage).
struct BlockGroup {
  std::array<std::size_t, 4> shell{};
  std::vector<std::pair<std::size_t, std::size_t>> samples;  ///< (sample id, position inside the block)
};

/// Basis in each slot of a sampled data set (1e: orb orb; 3c: orb orb aux; 4c: orb x4).
inline std::array<const Basis*, 4> slot_bases(const Dataset& d, const Setup& s) {
  const int n = arity_of(d.op);
  std::array<const Basis*, 4> b{&*s.orb, &*s.orb, &*s.orb, &*s.orb};
  if (n == 3) b[2] = &*s.aux;
  return b;
}

/// Decode flat indices into shell blocks. Groups are sorted by shell tuple (deterministic).
inline std::vector<BlockGroup> group_samples(const Dataset& d, const Setup& s, const std::vector<std::int64_t>& index) {
  const int n = arity_of(d.op);
  const auto bases = slot_bases(d, s);
  if (d.shape.size() != static_cast<std::size_t>(n)) throw std::runtime_error(d.name + ": shape/arity mismatch");
  std::array<std::vector<std::size_t>, 4> start;  // shell start offsets per slot
  for (int k = 0; k < n; ++k) {
    for (std::size_t i = 0; i < bases[k]->nshell(); ++i) start[k].push_back(bases[k]->shell(i).offset);
    if (bases[k]->nbf() != d.shape[k]) throw std::runtime_error(d.name + ": basis size does not match stored shape");
  }
  struct Rec { std::array<std::size_t, 4> shell; std::size_t id, pos; };
  std::vector<Rec> recs(index.size());
  for (std::size_t id = 0; id < index.size(); ++id) {
    std::size_t flat = static_cast<std::size_t>(index[id]);
    std::array<std::size_t, 4> f{};
    for (int k = n - 1; k >= 0; --k) { f[k] = flat % d.shape[k]; flat /= d.shape[k]; }
    if (flat != 0) throw std::runtime_error(d.name + ": sample index out of range");
    Rec r{};
    r.id = id;
    std::size_t pos = 0;
    for (int k = 0; k < n; ++k) {
      const auto it = std::upper_bound(start[k].begin(), start[k].end(), f[k]);
      const std::size_t sh = static_cast<std::size_t>(it - start[k].begin()) - 1;
      r.shell[k] = sh;
      pos = pos * static_cast<std::size_t>(bases[k]->shell(sh).nfunc) + (f[k] - start[k][sh]);
    }
    r.pos = pos;
    recs[id] = r;
  }
  std::sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) {
    return a.shell != b.shell ? a.shell < b.shell : a.id < b.id;
  });
  std::vector<BlockGroup> groups;
  for (const Rec& r : recs) {
    if (groups.empty() || groups.back().shell != r.shell) {
      groups.emplace_back();
      groups.back().shell = r.shell;
    }
    groups.back().samples.emplace_back(r.id, r.pos);
  }
  return groups;
}

// ---- random-shell blocks: packed shell parameters ---------------------------------------------
// Packed float64 array, per block, per shell: l nprim ncontr cx cy cz exps[nprim] coefs[ncontr*nprim].
inline void pack_shell(std::vector<double>& out, const Shell& s) {
  out.push_back(s.l);
  out.push_back(static_cast<double>(s.exponents.size()));
  out.push_back(s.ncontr);
  for (double c : s.center) out.push_back(c);
  out.insert(out.end(), s.exponents.begin(), s.exponents.end());
  out.insert(out.end(), s.coefficients.begin(), s.coefficients.end());
}
/// Unpacks all shells (blocks consecutive, arity shells per block).
inline std::vector<std::vector<Shell>> unpack_blocks(const std::vector<double>& pk, std::size_t nblocks,
                                                     std::size_t arity) {
  std::vector<std::vector<Shell>> blocks;
  std::size_t p = 0;
  for (std::size_t b = 0; b < nblocks; ++b) {
    std::vector<Shell> sh;
    for (std::size_t a = 0; a < arity; ++a) {
      if (p + 6 > pk.size()) throw std::runtime_error("packed shells truncated");
      Shell s;
      s.l = static_cast<int>(pk[p]);
      const std::size_t np = static_cast<std::size_t>(pk[p + 1]);
      s.ncontr = static_cast<int>(pk[p + 2]);
      s.center = {pk[p + 3], pk[p + 4], pk[p + 5]};
      p += 6;
      const std::size_t nc = np * static_cast<std::size_t>(s.ncontr);
      if (p + np + nc > pk.size()) throw std::runtime_error("packed shells truncated");
      s.exponents.assign(pk.begin() + static_cast<std::ptrdiff_t>(p), pk.begin() + static_cast<std::ptrdiff_t>(p + np));
      p += np;
      s.coefficients.assign(pk.begin() + static_cast<std::ptrdiff_t>(p), pk.begin() + static_cast<std::ptrdiff_t>(p + nc));
      p += nc;
      sh.push_back(std::move(s));
    }
    blocks.push_back(std::move(sh));
  }
  if (p != pk.size()) throw std::runtime_error("packed shells: trailing data");
  return blocks;
}

/// gtoint values for every stored sample of a sampled/blocks data set. `block_max` (optional) receives the
/// max |element| of the shell block holding each sample.
struct Loaded {
  std::vector<double> values;       // stored reference values
  std::vector<std::int64_t> index;  // sampled / blocks
  std::vector<double> scale;        // blockmax
  std::vector<double> shells;       // blocks
  std::vector<std::size_t> shape;
};

inline Loaded load_data(const fs::path& dir, const Dataset& d) {
  Loaded l;
  l.values = read_npy_f64(dir / d.file, &l.shape);
  if (!d.index_file.empty()) l.index = read_npy_i64(dir / d.index_file);
  if (!d.scale_file.empty()) l.scale = read_npy_f64(dir / d.scale_file);
  if (!d.shells_file.empty()) l.shells = read_npy_f64(dir / d.shells_file);
  return l;
}

inline std::vector<double> compute_sampled(const Dataset& d, const Setup& s, const std::vector<std::int64_t>& index,
                                           std::vector<double>* block_max = nullptr) {
  std::vector<double> out(index.size(), 0.0);
  if (block_max) block_max->assign(index.size(), 0.0);
  const auto groups = group_samples(d, s, index);
  const auto bases = slot_bases(d, s);
  const int n = arity_of(d.op);
  Engine e(d.angular);
  for (const BlockGroup& g : groups) {
    std::array<ShellView, 4> v{};
    for (int k = 0; k < n; ++k) v[k] = bases[k]->shell(g.shell[k]);
    const auto blk = eval_block(e, d, s.charges, v.data());
    double mx = 0.0;
    if (block_max) for (double x : blk) mx = std::max(mx, std::abs(x));
    for (const auto& [id, pos] : g.samples) {
      out[id] = blk[pos];
      if (block_max) (*block_max)[id] = mx;
    }
  }
  return out;
}

inline std::vector<double> compute_blocks(const Dataset& d, const std::vector<double>& packed,
                                          const std::vector<std::int64_t>& index,
                                          std::vector<double>* block_max = nullptr) {
  const std::size_t arity = static_cast<std::size_t>(arity_of(d.op));
  const auto blocks = unpack_blocks(packed, d.classes.size(), arity);
  if (index.size() % 2 != 0) throw std::runtime_error(d.name + ": block index must hold (block, element) pairs");
  const std::size_t ns = index.size() / 2;
  std::vector<double> out(ns, 0.0);
  if (block_max) block_max->assign(ns, 0.0);
  Engine e(d.angular);
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    bool used = false;
    for (std::size_t i = 0; i < ns && !used; ++i) used = static_cast<std::size_t>(index[2 * i]) == b;
    if (!used) continue;
    std::vector<Basis> bs;
    bs.reserve(arity);
    for (std::size_t a = 0; a < arity; ++a) bs.emplace_back(std::vector<Shell>{blocks[b][a]}, d.angular);
    std::array<ShellView, 4> v{};
    for (std::size_t a = 0; a < arity; ++a) v[a] = bs[a].shell(0);
    const auto blk = eval_block(e, d, {}, v.data());
    double mx = 0.0;
    for (double x : blk) mx = std::max(mx, std::abs(x));
    for (std::size_t i = 0; i < ns; ++i) {
      if (static_cast<std::size_t>(index[2 * i]) != b) continue;
      const std::size_t pos = static_cast<std::size_t>(index[2 * i + 1]);
      if (pos >= blk.size()) throw std::runtime_error(d.name + ": block sample index out of range");
      out[i] = blk[pos];
      if (block_max) (*block_max)[i] = mx;
    }
  }
  return out;
}

/// Recompute a whole data set with the public gtoint API (values aligned with the stored values).
inline std::vector<double> compute_dataset(const Dataset& d, const Loaded& l, std::vector<double>* block_max = nullptr) {
  if (d.storage == "blocks") return compute_blocks(d, l.shells, l.index, block_max);
  const Setup s = make_setup(d);
  if (d.storage == "sampled") return compute_sampled(d, s, l.index, block_max);
  return compute_full(d, s);
}

// ============================================================================ comparison
struct Verdict {
  bool ok = true;
  double worst_ratio = 0.0;  ///< max |d| / tol
  double max_abs = 0.0;
  std::size_t worst = 0;
  std::string message;
};

inline Verdict compare_dataset(const Dataset& d, const Loaded& l, const std::vector<double>& ours) {
  Verdict v;
  std::ostringstream os;
  os.precision(17);
  if (ours.size() != l.values.size()) {
    v.ok = false;
    os << d.name << ": size mismatch, ours " << ours.size() << " vs stored " << l.values.size();
    v.message = os.str();
    return v;
  }
  if (d.tol_mode == "blockmax" && l.scale.size() != l.values.size()) {
    v.ok = false;
    v.message = d.name + ": scale array missing or of wrong size";
    return v;
  }
  double worst = -1.0;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    const double ref = l.values[i];
    const double tol = d.tol_abs + d.tol_rel * (d.tol_mode == "blockmax" ? l.scale[i] : std::abs(ref));
    const double dd = std::abs(ours[i] - ref);
    const double ratio = std::isfinite(dd) ? dd / tol : std::numeric_limits<double>::infinity();
    v.max_abs = std::isfinite(dd) ? std::max(v.max_abs, dd) : std::numeric_limits<double>::infinity();
    if (ratio > worst) { worst = ratio; v.worst = i; }
  }
  v.worst_ratio = worst < 0 ? 0.0 : worst;
  v.ok = v.worst_ratio <= 1.0;
  os << d.name << " [" << d.source << ", " << d.storage << "]: max_abs=" << v.max_abs << " worst/tol=" << v.worst_ratio;
  if (!ours.empty()) {
    os << "; worst element #" << v.worst;
    if (d.storage == "sampled") os << " (flat index " << l.index[v.worst] << ")";
    if (d.storage == "blocks") {
      const std::size_t b = static_cast<std::size_t>(l.index[2 * v.worst]);
      os << " (block " << b << ", element " << l.index[2 * v.worst + 1] << ", class";
      if (b < d.classes.size()) for (int x : d.classes[b]) os << " " << x;
      os << ")";
    }
    os << ": ours=" << ours[v.worst] << " ref=" << l.values[v.worst];
  }
  v.message = os.str();
  return v;
}

/// Load + recompute + compare one data set.
inline Verdict check_dataset(const fs::path& dir, const Dataset& d) {
  const Loaded l = load_data(dir, d);
  const std::vector<double> ours = compute_dataset(d, l);
  return compare_dataset(d, l, ours);
}

}  // namespace gtoint::testing::golden
