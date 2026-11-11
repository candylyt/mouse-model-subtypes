"""
Step 01 - load the mouse dataset (GEO GSE42640, Pfefferle et al. 2013).
Reads data/raw/GSE42640_family.soft.gz line by line (low memory) and writes
  data/processed/mouse_expr.csv     110 samples x mouse gene symbols; values = Lowess-normalised log2 ratios
                                    vs a common mouse reference RNA (GEO "VALUE" column); NaN where a chip
                                    does not measure that gene
  data/processed/mouse_samples.csv  sample_id, title, platform (chip), tumor_or_normal, model_draft
How: probe -> gene symbol per chip (4 Agilent platforms), upper-cased; probes labelled with several
names ("FOXA1|LOC100047556") keep the real gene name, ambiguous probes are skipped; several probes for
one gene are averaged. model_draft is parsed from the sample title and replaced by step 02.
Run: python scripts/01_load_mouse_data.py   (~2-3 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import config` works
import config as C
import gzip, re
import pandas as pd


PLACEHOLDER = re.compile(r"^(LOC\d+|EG\d+|GM\d+|LOC_.*)$")
CLONE = re.compile(r"^\d{7}[A-Z]\d{2}RIK$|^[A-Z]{1,2}\d{6}$")
def clean_symbol(raw):
    """Some chips label a probe 'FOXA1|LOC100047556'. Drop placeholder / clone names,
    keep the gene name if exactly one real name remains; otherwise skip (ambiguous)."""
    toks = [t.strip().upper() for t in raw.split("|") if t.strip()]
    if len(toks) == 1:
        return toks[0]
    real = [t for t in toks if not PLACEHOLDER.match(t)]
    named = [t for t in real if not CLONE.match(t)]
    pick = named if named else real
    return pick[0] if len(pick) == 1 else None

SOFT = C.GEO_SOFT
C.PROCESSED.mkdir(parents=True, exist_ok=True)
GENE_COLS = ("GENE_SYMBOL", "Gene Symbol")

plat_map = {}          # platform id -> {probe id -> gene symbol}
samples = {}           # gsm -> dict(title, platform, description)
expr = {}              # gsm -> Series (gene -> mean value)

section = cur_plat = cur_gsm = None
in_table = False
header = None
gene_idx = None
vals = None

def finish_sample():
    if cur_gsm is None or vals is None:
        return
    pm = plat_map[samples[cur_gsm]["platform"]]
    d = {}
    for pid, v in vals:
        g = pm.get(pid)
        if g:
            d.setdefault(g, []).append(v)
    expr[cur_gsm] = pd.Series({g: sum(x) / len(x) for g, x in d.items()})

with gzip.open(SOFT, "rt", errors="replace") as f:
    for line in f:
        line = line.rstrip("\n")
        if line.startswith("^PLATFORM"):
            finish_sample(); vals = None
            section, cur_plat = "plat", line.split("=")[1].strip()
            plat_map[cur_plat] = {}; in_table = False
        elif line.startswith("^SAMPLE"):
            finish_sample(); vals = None
            section, cur_gsm = "sample", line.split("=")[1].strip()
            samples[cur_gsm] = {"sample_id": cur_gsm}; in_table = False
        elif line.startswith("^SERIES"):
            section = "series"
        elif line.startswith("!platform_table_begin"):
            in_table, header = True, None
        elif line.startswith("!platform_table_end") or line.startswith("!sample_table_end"):
            in_table = False
        elif line.startswith("!sample_table_begin"):
            in_table, header, vals = True, None, []
        elif in_table:
            parts = line.split("\t")
            if header is None:
                header = parts
                if section == "plat":
                    gene_idx = next(header.index(c) for c in GENE_COLS if c in header)
                else:
                    v_idx = header.index("VALUE")
                continue
            if section == "plat":
                if len(parts) > gene_idx and parts[gene_idx].strip():
                    sym = clean_symbol(parts[gene_idx])   # also upper-cases (chips differ in capitalization)
                    if sym:
                        plat_map[cur_plat][parts[0]] = sym
            else:
                try:
                    vals.append((parts[0], float(parts[v_idx])))
                except (ValueError, IndexError):
                    pass          # missing value
        elif section == "sample":
            if line.startswith("!Sample_title"):
                samples[cur_gsm]["title"] = line.split("=", 1)[1].strip()
            elif line.startswith("!Sample_platform_id"):
                samples[cur_gsm]["platform"] = line.split("=", 1)[1].strip()
            elif line.startswith("!Sample_description") and "Mammary" in line:
                samples[cur_gsm]["description"] = line.split("=", 1)[1].strip()
finish_sample()

# ---- expression: samples x genes
E = pd.DataFrame(expr).T.sort_index()
E.to_csv(C.MOUSE_EXPR)

# ---- sample table with a DRAFT model label parsed from the title
RULES = [  # (regex on title, model name)
    (r"norm", "Normal"),
    (r"p53null", "Trp53-/-"), (r"p53het", "Trp53+/-"), (r"p18null", "p18-/-"),
    (r"C3\(1\)[-_]?Tag", "C3(1)-Tag"), (r"Aib1", "MMTV-Aib1"), (r"FGF3", "MMTV-Fgf3"),
    (r"HRAS", "MMTV-Hras"), (r"Wap_Myc", "Wap-Myc"), (r"MMTV_Myc", "MMTV-Myc"),
    (r"MMTV[_-]Neu", "MMTV-Neu"), (r"PyMT", "MMTV-PyMT"), (r"Wnt1", "MMTV-Wnt1"),
    (r"_Rb_", "Rb"), (r"PIK3CA|Pik3ca", "Pik3ca"), (r"STAT1", "Stat1-/-"),
]
def model_of(t):
    for rx, name in RULES:
        if re.search(rx, t, re.I if name == "Normal" else 0):
            return name
    return "UNMATCHED"
S = pd.DataFrame(samples.values())
S["tumor_or_normal"] = S["description"].apply(lambda d: "tumor" if "Tumor" in str(d) else "normal")
S["model_draft"] = S["title"].apply(model_of)
S[["sample_id", "title", "platform", "tumor_or_normal", "model_draft"]].to_csv(C.MOUSE_SAMPLES, index=False)

print("expression matrix (samples x genes):", E.shape)
print("genes measured on every sample:", int(E.notna().all().sum()))
print("\nsamples per platform:\n", S["platform"].value_counts().to_string())
print("\nmodel_draft x tumor/normal:\n", pd.crosstab(S["model_draft"], S["tumor_or_normal"]).to_string())
print("\nmarker genes present:", [g for g in ["KRT5","KRT14","ESR1","FOXA1"] if g in E.columns])
