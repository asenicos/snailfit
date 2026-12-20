# =====================================================================
# Read all *_AP_results.csv files from a folder -> one combined data frame
# Then print every condition x cell_id combination and its entry count
# =====================================================================

## ---- 1. Settings ----------------------------------------------------
data_dir     <- "D:/2020/snails/results/rats/rats_new"   # <-- change to your folder
file_pattern <- "_AP_results\\.csv$"       # only AP-result files
recursive    <- FALSE                      # TRUE = also search subfolders
save_combined <- TRUE                     # TRUE = write merged CSV
out_file      <- file.path(data_dir, "rats_combined_AP_results.csv")

## ---- 2. Find files --------------------------------------------------
files <- list.files(data_dir, pattern = file_pattern,
                    full.names = TRUE, recursive = recursive)

if (length(files) == 0L)
  stop("No files matching '", file_pattern, "' found in: ", data_dir)

cat("Found", length(files), "file(s):\n")
cat(paste0("  - ", basename(files), collapse = "\n"), "\n\n")

## ---- 3. Read one file (everything as text first) --------------------
# Reading as character avoids rbind errors when a column is empty/logical
# in one file but numeric in another. Types are fixed afterwards.
read_one <- function(f) {
  d <- read.csv(f,
                stringsAsFactors = FALSE,
                check.names      = FALSE,
                na.strings       = c("", "NA", "NaN", "None", "none", "null"))
  d[] <- lapply(d, as.character)
  d$source_file <- basename(f)          # keep track of origin
  d
}

lst <- lapply(files, function(f) {
  tryCatch(read_one(f),
           error = function(e) { warning("Skipped ", basename(f), ": ", e$message); NULL })
})
lst <- Filter(Negate(is.null), lst)
if (!length(lst)) stop("No file could be read.")

## ---- 4. Combine (union of columns, missing filled with NA) ----------
all_cols <- unique(unlist(lapply(lst, names)))
lst <- lapply(lst, function(d) {
  miss <- setdiff(all_cols, names(d))
  if (length(miss)) d[miss] <- NA_character_
  d[all_cols]
})
dat <- do.call(rbind, lst)
rownames(dat) <- NULL

## ---- 5. Restore sensible column types -------------------------------
keep_text <- c("filename", "cell_id", "condition", "path", "source_file")

for (nm in setdiff(names(dat), keep_text)) {
  x <- dat[[nm]]
  xl <- tolower(trimws(x))
  if (all(is.na(xl) | xl %in% c("true", "false"))) {          # True/False columns
    dat[[nm]] <- ifelse(is.na(xl), NA, xl == "true")
  } else {
    dat[[nm]] <- type.convert(x, as.is = TRUE)                # numeric / integer
  }
}

cat("Combined data:", nrow(dat), "rows x", ncol(dat), "columns\n")
cat("Columns:", paste(names(dat), collapse = ", "), "\n\n")

## ---- 6. All condition x cell_id combinations + counts ---------------
cat("=== Entries per condition / cell_id ===\n")

counts <- as.data.frame(table(condition = dat$condition,
                              cell_id   = dat$cell_id),
                        stringsAsFactors = FALSE)
counts <- counts[counts$Freq > 0, , drop = FALSE]
counts <- counts[order(counts$condition, counts$cell_id), ]
names(counts)[names(counts) == "Freq"] <- "n_entries"
print(counts, row.names = FALSE)

cat("\nTotal entries:", nrow(dat),
    "| combinations:", nrow(counts), "\n\n")

## cross-tab view (conditions as rows, cells as columns)
cat("=== Cross-tab (condition x cell_id) ===\n")
print(addmargins(table(dat$condition, dat$cell_id)))

## ---- 7. Richer per-group overview (files / sweeps / APs) ------------
grp <- split(dat, list(dat$condition, dat$cell_id), drop = TRUE)

overview <- do.call(rbind, lapply(grp, function(g) data.frame(
  condition = g$condition[1],
  cell_id   = g$cell_id[1],
  n_entries = nrow(g),                                             # AP rows
  n_files   = length(unique(g$filename)),
  n_sweeps  = length(unique(paste(g$filename, g$sweep_number))),
  stringsAsFactors = FALSE
)))
rownames(overview) <- NULL

cat("\n=== Overview ===\n")
print(overview, row.names = FALSE)

## ---- 8. Optional save ----------------------------------------------
if (save_combined) {
  write.csv(dat, out_file, row.names = FALSE, na = "")
  cat("\nSaved:", out_file, "\n")
}

# 'dat' is the combined data frame for all further analysis, e.g.
# aggregate(half_width_ms ~ condition + cell_id, data = dat, FUN = mean)

######9. plotting
