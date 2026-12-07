VALID_ON_FAILURE_OPTS = ["raise", "warn", "continue"]

FOCUS = "Case samples to be matched."
BACKGROUND = "Possible control samples to match to cases."
ITERATIONS = "Number of matching iterations to perform."
DC = "Discrete category column name."
NC = "Numeric category column name and tolerance."
FAIL = (
    "Whether to 'raise' an error, 'warn', or 'continue' (silently) when "
    "no matches are found for a focus sample."
)
STRICT = (
    "Whether to perform strict matching such that all cases must be "
    "matched to a control."
)
JOBS = "Number of CPUs to use for parallelization."
SEED = "Integer to use as random seed."
OUTPUT = "Path to save matches."

MATCHES = "Path to a case-match TSV produced by 'shuffle' or 'match-groups'."
VALUES = "Path to a two-column TSV (sample_id, value) for univariate testing."
DISTANCE_MATRIX = (
    "Path to a square, tab-separated distance matrix with a header row and "
    "index column of sample IDs."
)
TEST = (
    "Statistical test to use.  Independent: 't' / 'ttest' / 't-test', "
    "'mw' / 'mann-whitney'.  Paired: 'paired-t' / 'ttest-rel', "
    "'wilcoxon' / 'wilcoxon-sr'."
)
PERMUTATIONS = "Number of PERMANOVA permutations."
PAIRED_PERMANOVA = (
    "Whether to permute case and control labels only within matched pairs, "
    "which respects the matched design.  With few pairs every swap is "
    "enumerated (method 'PERMANOVA (paired, exact)')."
)
PERMANOVA_SEED = (
    "Non-negative integer seed for reproducible p-values.  Seeding unpaired "
    "PERMANOVA requires scikit-bio 0.6.3 or later (QIIME 2 2025.10 and "
    "earlier ship older versions); paired PERMANOVA can be seeded on any "
    "version."
)
CATEGORIES = "Metadata column(s) to include in the covariate-balance report."

N_CONTROLS = "Number of distinct controls to assign per case (k in k:1 matching)."
