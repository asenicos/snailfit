suppressPackageStartupMessages(library(ggplot2))
suppressPackageStartupMessages(library(dplyr))
suppressPackageStartupMessages(library(signal))   # install.packages("signal") once

# ------------------------------- options ----------------------------------
args          <- commandArgs(trailingOnly = TRUE)
FOLDER        <- if (length(args) >= 1) args[1] else "D:/2020/snails/results/cmd/cmd_means"
OUT_BASE      <- "cmd_APshape_phase_mean"
SAVE_PLOTS    <- TRUE
PNG_DPI       <- 300
TIME_MIN      <- -100   # ms
TIME_MAX      <-  100   # ms
DVDT_MIN      <-  0.01   # mV/ms, threshold on |dV/dt|; 0 disables
SMOOTH_WIN_MS <-  0.5   # Savitzky-Golay window in ms
SG_ORDER      <-  3
N_GRID        <- 10000

FOLDER <- sub("[/\\]+$", "", FOLDER)

# ---------------------- load ----------------------------------------------
csv_files <- list.files(FOLDER, pattern = "\\.csv$", recursive = TRUE, full.names = TRUE)
if (!length(csv_files)) stop("No .csv files found in '", FOLDER, "'.")
csv_files <- gsub("\\\\", "/", csv_files)

parts <- lapply(csv_files, function(f) {
  df <- read.csv(f, stringsAsFactors = FALSE)
  need <- c("time_ms", "mean_voltage_mV")
  if (!all(need %in% names(df))) {
    warning(sprintf("%s skipped: missing %s", f, paste(setdiff(need, names(df)), collapse = ", ")))
    return(NULL)
  }
  df <- df[order(df$time_ms), ]
  df <- df[!is.na(df$time_ms) & !is.na(df$mean_voltage_mV), ]
  df <- df[!duplicated(df$time_ms), ]
  
  root   <- paste0(gsub("\\\\", "/", FOLDER), "/")
  rel    <- if (startsWith(f, root)) substr(f, nchar(root) + 1, nchar(f)) else basename(f)
  pieces <- strsplit(rel, "/")[[1]]
  df$subfolder <- if (length(pieces) >= 2) pieces[1] else "(root)"
  df$file      <- basename(f)
  df$grp       <- interaction(df$subfolder, df$file)
  
  # NOTE: raw data intentionally has NO dVdt column; nothing below asks it of `data`
  df[, c("time_ms", "mean_voltage_mV", "subfolder", "file", "grp")]
})

data <- do.call(rbind, Filter(Negate(is.null), parts))
if (is.null(data) || !nrow(data)) stop("No usable CSV files.")
message("Stage 1 OK: loaded ", nrow(data), " rows, ", length(unique(data$grp)), " files")

# ---------------------- window --------------------------------------------
data <- data[data$time_ms >= TIME_MIN & data$time_ms <= TIME_MAX, ]
if (!nrow(data)) stop(sprintf("No data inside window [%g, %g] ms.", TIME_MIN, TIME_MAX))
data <- data[order(data$grp, data$time_ms), ]
time_grid <- seq(TIME_MIN, TIME_MAX, length.out = N_GRID)

# ---------------------- SG smoothing per file -----------------------------
smooth_trace <- function(df, grid) {
  if (nrow(df) < 8) return(NULL)
  dt_raw <- median(diff(df$time_ms))
  dt     <- min(dt_raw, SMOOTH_WIN_MS / 10)
  tg     <- seq(min(df$time_ms), max(df$time_ms), by = dt)
  if (length(tg) < 10) return(NULL)
  v_raw  <- approx(df$time_ms, df$mean_voltage_mV, xout = tg)$y
  
  n_win <- 2 * floor(SMOOTH_WIN_MS / dt / 2) + 1
  if (n_win <= SG_ORDER + 1 || n_win >= length(tg)) return(NULL)
  
  v_s <- sgolayfilt(v_raw, p = SG_ORDER, n = n_win, m = 0, ts = dt)
  d_s <- sgolayfilt(v_raw, p = SG_ORDER, n = n_win, m = 1, ts = dt)
  
  data.frame(
    time_ms         = grid,
    mean_voltage_mV = approx(tg, v_s, xout = grid, rule = 1)$y,
    dVdt            = approx(tg, d_s, xout = grid, rule = 1)$y,
    subfolder       = df$subfolder[1],
    grp             = df$grp[1]
  )
}

smooth_list <- lapply(split(data, data$grp), smooth_trace, grid = time_grid)
smooth_data <- do.call(rbind, Filter(Negate(is.null), smooth_list))
if (is.null(smooth_data) || !nrow(smooth_data)) stop("smooth_trace() returned nothing.")
stopifnot("dVdt" %in% names(smooth_data))
message("Stage 2 OK: smoothed ", length(unique(smooth_data$grp)), " files")

# ---------------------- average -------------------------------------------
avg_data <- smooth_data %>%
  group_by(subfolder, time_ms) %>%
  summarise(
    mean_voltage_mV = mean(mean_voltage_mV, na.rm = TRUE),
    dVdt            = mean(dVdt,            na.rm = TRUE),
    .groups = "drop"
  ) %>%
  dplyr::filter(is.finite(mean_voltage_mV), is.finite(dVdt)) %>%
  arrange(subfolder, time_ms)
message("Stage 3 OK: averaged -> ", nrow(avg_data), " rows")

print(avg_data %>% group_by(subfolder) %>%
        summarise(peak_dVdt = max(dVdt, na.rm = TRUE), .groups = "drop"))

# ---------------------- mask + plot ---------------------------------------
mask_low_slope <- function(df) {
  keep <- !is.na(df$dVdt) & abs(df$dVdt) >= DVDT_MIN
  df$mean_voltage_mV[!keep] <- NA_real_
  df$dVdt[!keep]            <- NA_real_
  df
}

data_plot     <- mask_low_slope(smooth_data)
avg_data_plot <- mask_low_slope(avg_data)

# IMPORTANT: no top-level data/aes here — every layer carries its own
p <- ggplot() +
  #geom_path(data = data_plot, aes(x = mean_voltage_mV, y = dVdt, color = subfolder, group = grp), alpha = 0.4, linewidth = 0.6, na.rm = TRUE) +
  geom_path(data = avg_data_plot,
            aes(x = mean_voltage_mV, y = dVdt, color = subfolder),
            linewidth = 1.5, alpha = 1, na.rm = TRUE) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50", alpha = 0.5) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50", alpha = 0.5) +
  labs(title    = "Action Potential Phase Plots (Voltage vs dV/dt)",
       subtitle = sprintf("Window %g..%g ms | |dV/dt| >= %g mV/ms | SG %.1f ms, order %d",
                          TIME_MIN, TIME_MAX, DVDT_MIN, SMOOTH_WIN_MS, SG_ORDER),
       x = "Membrane Voltage (mV)", y = "dV/dt (mV/ms)", color = "Subfolder") +
  theme_classic() +
  theme(plot.title = element_text(hjust = 0.5),
        plot.subtitle = element_text(hjust = 0.5))

print(p)
message("Stage 4 OK: plot rendered")

if (SAVE_PLOTS) {
  ggsave(paste0(OUT_BASE, ".png"), plot = p, path = FOLDER, width = 12, height = 8, dpi = PNG_DPI)
  suppressPackageStartupMessages(library(svglite))
  ggsave(paste0(OUT_BASE, ".svg"), plot = p, path = FOLDER, width = 12, height = 8)
}
