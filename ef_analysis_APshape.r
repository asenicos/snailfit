#!/usr/bin/env Rscript
# ============================================================================
# load_and_plot.R
#
# 1) Loads every .csv file found inside FOLDER (recursively, subfolders too).
# 2) Combines them into a single data frame `data`.
# 3) Plots mean_voltage_mV (y-axis) vs time_ms (x-axis), x from -100 to +300 ms,
#    y spanning all values in the data.
# 4) Curves are colored and labelled by the subfolder each file comes from.
# 5) Optionally saves the plot as SVG (vector) and PNG at 600 dpi.
#
# Usage:   Rscript load_and_plot.R "C:/path/to/folder"
#          (or run interactively after editing FOLDER below)
# Requires: ggplot2, svglite (only for the SVG export)
# ============================================================================

suppressPackageStartupMessages(library(ggplot2))

## ------------------------------- options ---------------------------------- ##
args       <- commandArgs(trailingOnly = TRUE)
FOLDER     <- if (length(args) >= 1) args[1] else "D:/2020/snails/results/mean_pd"
OUT_BASE   <- "Pd_APshape"    # base name of the saved files (.svg/.png added)
SAVE_PLOTS <- TRUE              # FALSE -> display only, do not save
PNG_DPI    <- 300               # raster resolution (SVG is vector: dpi n/a)

FOLDER <- sub("[/\\\\]+$", "", FOLDER)   # drop trailing separator if present

## ---------------------- find and load all CSV files ----------------------- ##
csv_files <- list.files(FOLDER, pattern = "\\.csv$", recursive = TRUE,
                        full.names = TRUE)
if (!length(csv_files)) stop("No .csv files found in '", FOLDER, "'.")
csv_files <- gsub("\\\\", "/", csv_files)   # unify path separators to "/"

parts <- lapply(csv_files, function(f) {
  df <- read.csv(f, stringsAsFactors = FALSE)
  need <- c("time_ms", "mean_voltage_mV")
  if (!all(need %in% names(df))) {
    warning(sprintf("%s skipped: missing column(s): %s", f,
                    paste(setdiff(need, names(df)), collapse = ", ")))
    return(NULL)
  }
  # subfolder name = first path element relative to FOLDER;
  # files directly in FOLDER get the label "(root)".
  root   <- paste0(gsub("\\\\", "/", FOLDER), "/")
  rel    <- if (startsWith(f, root)) substr(f, nchar(root) + 1, nchar(f)) else basename(f)
  pieces <- strsplit(rel, "/")[[1]]
  
  df$subfolder <- if (length(pieces) >= 2) pieces[1] else "(root)"
  df$file      <- basename(f)
  df$grp       <- interaction(df$subfolder, df$file)   # one line per file
  df
})

data <- do.call(rbind, Filter(Negate(is.null), parts))
if (is.null(data)) stop("No usable CSV files found in '", FOLDER, "'.")
data <- data[order(data$grp, data$time_ms), ]          # sort within each curve

cat(sprintf("Loaded %d file(s): %d rows, %d subfolder group(s).\n",
            length(csv_files), nrow(data), length(unique(data$subfolder))))

## --------------------------------- plot ----------------------------------- ##
p <- ggplot(data, aes(x = time_ms, y = mean_voltage_mV)) +
  geom_line(aes(color = subfolder, group = grp), linewidth = 1.2)+   # size= on ggplot2 < 3.4
  scale_x_continuous(limits = c(-20, 30),
                   expand  = expansion(mult = c(0, 0)),
                   breaks  = seq(-20, 30, by = 5)) +
  scale_y_continuous(breaks  = seq(-80, 45, by = 5)) +
  labs(x     = "Time (ms)",
       y     = "Voltage (mV)",
       color = "Groups",
       title = "Pd")+theme_classic()+theme(plot.title = element_text(hjust = 0.5))
# No ylim() on purpose: the ordinate spans all values present in the data.
p

#averaged
p <- ggplot(data, aes(x = time_ms, y = mean_voltage_mV, color = subfolder)) +
  geom_line(aes(group = grp), alpha = 0.3, linewidth = 0.4) +          # individual traces
  stat_summary(aes(group = subfolder), fun = mean,
               geom = "line", linewidth = 1.2) +                       # mean per subfolder
  scale_x_continuous(limits = c(-20, 30), expand = expansion(mult = c(0, 0)),
                     breaks = seq(-20, 30, by = 5)) +
  scale_y_continuous(breaks = seq(-80, 45, by = 5)) +
  labs(x = "Time (ms)", y = "Voltage (mV)", color = "Groups", title = "Pd") +
  theme_classic() + theme(plot.title = element_text(hjust = 0.5)) +
  guides(color = guide_legend(override.aes = list(alpha = 1, linewidth = 1.2)))

## ---------------------------- save / display ------------------------------ ##
if (SAVE_PLOTS) {
  # Raster PNG at 600 dpi
  ggsave(paste0(OUT_BASE, ".png"), plot = p, path =FOLDER , width = 8, height = 5, dpi = PNG_DPI)
  
  # Vector SVG - needs the 'svglite' package: install.packages("svglite")
  suppressPackageStartupMessages(library(svglite))
  ggsave(paste0(OUT_BASE, ".svg"), plot = p, width = 8, height = 5)
} else {
  print(p)   # display in the RStudio / R graphics window
}
