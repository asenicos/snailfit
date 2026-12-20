
library(tidyverse)
library(ggbeeswarm)
library(ggh4x)
filter <- dplyr::filter
select <- dplyr::select   # MASS::select masks this one too
lag    <- dplyr::lag

# Load data
data_dir     <- "D:/2020/snails/results/cardio/"   # <-- change to your folder
dat <- read.csv(paste0(data_dir,"C1 2019_06_14_0000 Tyr_AP_results.csv"))

# Filename labels
dat <- dat %>%
  mutate(
    filename_label = tools::file_path_sans_ext(filename)
  )

# OPTIONAL: remove trailing replicate suffix
dat <- dat %>%
  mutate(
    filename_label = tools::file_path_sans_ext(filename),
    filename_label = str_remove(filename_label, "^2026_"),
    filename_label = str_replace_all(
      filename_label,
      "\\d+",
      function(x) as.character(as.integer(x))
    )
  )

# ---- Order conditions alphabetically -----------------------
condition_order <- sort(unique(as.character(dat$condition)))

dat <- dat %>%
  mutate(condition = factor(condition, levels = condition_order))

# ----------------------------------------------------------
# Build discrete x-axis with spacer categories
# ----------------------------------------------------------

# numeric-aware sort key: "cell2" < "cell10" (plain sort() would give cell10 first)
dat <- dat %>%
  mutate(
    cell_id    = as.character(cell_id),
    cell_order = suppressWarnings(as.numeric(str_extract(cell_id, "\\d+")))
  )

sample_positions <- dat %>%
  distinct(condition, filename_label, cell_id, cell_order) %>%
  arrange(condition, cell_order, cell_id, filename_label) %>%   # <-- sort by cell_id
  mutate(sample_id = paste(condition, filename_label, sep = "__"))

# Create a unique category for each sample
sample_positions <- sample_positions %>%
  mutate(
    sample_id = paste(condition, filename_label, sep = "__")
  )

# Insert empty spacer categories between conditions
x_levels <- character()
condition_labels <- data.frame(
  condition = character(),
  x_mid = numeric()
)

counter <- 0

for (i in seq_along(condition_order)) {
  
  cond <- condition_order[i]
  
  samples <- sample_positions %>% dplyr::filter(condition == cond)
  
  sample_levels <- samples$sample_id
  
  x_levels <- c(x_levels, sample_levels)
  
  condition_labels <- rbind(
    condition_labels,
    data.frame(
      condition = cond,
      x_mid = counter + (length(sample_levels) + 1) / 2
    )
  )
  
  counter <- counter + length(sample_levels)
  
  # Spacer between conditions
  if (i < length(condition_order)) {
    spacer <- paste0("SPACER_", i)
    x_levels <- c(x_levels, spacer)
    counter <- counter + 1
  }
}

# Convert sample ID to factor with spacer levels
sample_positions <- sample_positions %>%
  mutate(sample_id = factor(sample_id, levels = x_levels))

dat <- dat %>%
  left_join(
    sample_positions %>%
      select(condition, filename_label, sample_id),
    by = c("condition", "filename_label")
  )

# ----------------------------------------------------------
# Derived / combined parameters (row-wise, per AP)
# ----------------------------------------------------------
dat <- dat %>%
  mutate(
    spike_height_mV     = peak_voltage_mV - threshold_voltage_mV,   # your example
    ahp_depth_mV        = threshold_voltage_mV - ahp_min_voltage_mV,
    peak_to_ahp_ratio  = spike_height_mV / ahp_depth_mV,
    repolarization_time_ms = ahp_min_time_ms-peak_time_ms,
    relative_threshold_mV = threshold_voltage_mV - resting_baseline_mV
  )

# ----------------------------------------------------------
# - Long format + outlier filtering (3 SD)
# ----------------------------------------------------------
"""
parameters <- dat %>%
  select(where(is.numeric)) %>%
  names()
parameters <- trimws(parameters) 

dat_long <- dat %>%
  pivot_longer(
    cols = all_of(parameters),
    names_to = "parameter",
    values_to = "value"
  ) %>%
  group_by(parameter, condition) %>%
  mutate(
    z_score = ifelse(
      sd(value, na.rm = TRUE) > 0,
      (value - mean(value, na.rm = TRUE)) /
        sd(value, na.rm = TRUE),
      0
    )
  ) %>%
  ungroup() %>%
  filter(
    is.na(z_score) | abs(z_score) <= 3
  ) %>%
  select(-z_score)
"""
# ----------------------------------------------------------
# Long format
# ----------------------------------------------------------

parameters <- dat %>%
  select(where(is.numeric)) %>%
  names()

dat_long <- dat %>%
  pivot_longer(
    cols = all_of(parameters),
    names_to = "parameter",
    values_to = "value"
  )

# ----------------------------------------------------------
# Plotting function
# ----------------------------------------------------------

plot_parameters <- function(parameter_names = NULL) {
  
  plot_data <- dat_long
  
  if (!is.null(parameter_names)) {
    plot_data <- plot_data %>%
      filter(parameter %in% parameter_names)
  }
  
  #require at least 2 observations per sample
  points_data <- plot_data %>%
    filter(is.finite(value)) %>%
    group_by(parameter, sample_id) %>%
    filter(n() >= 2) %>%
    ungroup()
  
  ggplot() +
    
    # Violin layer
    geom_violin(
      data = points_data,
      aes(
        x = sample_id,
        y = value,
        fill = cell_id,#condition,
        group = sample_id
      ),
      trim = FALSE,
      width = 2.2,
      alpha = 0.35,
      color = "grey30",
      linewidth = 0.3
    ) +
    
    # Beeswarm layer
    geom_beeswarm(
      data = points_data,
      aes(
        x = sample_id,
        y = value,
        color = cell_id,#condition
      ),
      #color = "black",
      size = 0.4,
      alpha = 0.65,
      cex = 0.05,
      priority = "density"
    ) +
    
    facet_wrap(
      ~ parameter,
      scales = "free_y"
    ) +
    
    scale_x_discrete(
      limits = x_levels,
      labels = function(x) {
        ifelse(
          grepl("^SPACER_", x),
          "",
          sub(".*__", "", x)
        )
      }
    ) +
    
    labs(x = NULL, y = NULL) +
    
    theme_classic() +
    
    theme(
      axis.text.x = element_text(
        angle = 45,
        hjust = 1,
        vjust = 1,
        size = 6
      ),
      strip.text = element_text(
        face = "bold",
        size = 7
      ),
      legend.position = "bottom",
      panel.spacing = unit(1.2, "lines"),
      plot.margin = margin(
        10, 10, 35, 10
      )
    )+
    theme(
      axis.text.x      = element_text(angle = 90, hjust = 1, vjust = 0.5, size = 5),
      strip.text       = element_text(face = "bold", size = 6),
      strip.background = element_rect(fill = "grey95"),
      panel.grid.minor = element_blank(),
      legend.position  = "bottom"
    )
}

# ----------------------------------------------------------
# Plot all parameters
# ----------------------------------------------------------
p_all <- plot_parameters(setdiff(parameters, c("voltage_channel","current_channel", "ap_number","sweep_number", "total_isis", "threshold_time_ms", "threshold20_time_ms", "passive_i_baseline_nA", "passive_i_steady_nA", "passive_di_nA", "passive_dv_mV", "passive_v_steady_mV", "passive_v_baseline_mV", "peak_time_ms", "total_aps_in_file", "dvdt_threshold_mV_per_ms", "ahp_min_time_ms", "ahp_return_time_ms")))
"""+
  facetted_pos_scales(
    y = list(
      parameter == "area_under_ap_mV_ms" ~
        scale_y_continuous(limits = c(0, 1000)),
      parameter == "half_width_ms" ~
        scale_y_continuous(limits = c(1, 20)),
      parameter == "ahp_latency_ms" ~
        scale_y_continuous(limits = c(0, 60)),
      parameter == "ahp_max_recovery_dvdt_mV_per_ms" ~
        scale_y_continuous(limits = c(0, 2)),
      parameter == "ahp_recovery_tau_ms" ~
        scale_y_continuous(limits = c(0, 1000)),
      parameter == "width_20_ms" ~
        scale_y_continuous(limits = c(0, 30)),
      parameter == "rise_time_ms" ~
        scale_y_continuous(limits = c(0, 10)),
      parameter == "rise_tau_10_90_ms" ~
        scale_y_continuous(limits = c(0, 5)),
      parameter == "rise_tau_20_80_ms" ~
        scale_y_continuous(limits = c(0, 5)),
      parameter == "sweep_isi_cv" ~
        scale_y_continuous(limits = c(0, 5)),
      parameter == "sweep_isi_mean_ms" ~
        scale_y_continuous(limits = c(0, 5000)),
      parameter == "threshold_to_ahp_latency_ms" ~
        scale_y_continuous(limits = c(5, 50)),
      parameter == "isi_ms" ~
        scale_y_continuous(limits = c(0, 10000)),
      parameter == "decay_tau_90_10_ms" ~
        scale_y_continuous(limits = c(0, 8)),
      parameter == "rise_tau_50_90_ms" ~
        scale_y_continuous(limits = c(0, 5)),
      parameter == "rise_tau_20_80_ms" ~
        scale_y_continuous(limits = c(0, 15)),
      parameter == "time_to_half_rise_ms" ~
        scale_y_continuous(limits = c(0, 10)),
      parameter == "time_to_max_decay_ms" ~
        scale_y_continuous(limits = c(0, 10)),
      parameter == "amp_ratio_2_1" ~
        scale_y_continuous(limits = c(0.9, 1.2)),
      parameter == "amp_ratio_last_first" ~
        scale_y_continuous(limits = c(0.1, 4.2)),
      parameter == "isi_ratio_23_12" ~
        scale_y_continuous(limits = c(0.9, 1.5)),
      parameter == "isi_ratio_last_first" ~
        scale_y_continuous(limits = c(0.9, 4.2)),
      parameter == "resting_baseline_mV" ~
        scale_y_continuous(limits = c(-80, -30)),
      parameter == "peak_to_ahp_ratio" ~
        scale_y_continuous(limits = c(-10, 10)),
      parameter == "repolarization_time_ms" ~
        scale_y_continuous(limits = c(0, 100))
      ))
"""

# Save
ggsave(
  paste0(data_dir,"multipanel_all_parameters.pdf"),
  p_all,
  width = 16,
  height = 12)

# ----------------------------------------------------------
# Plot selected parameters
# ----------------------------------------------------------
"""
p_selected <- plot_parameters(c("amplitude_mV", "half_width_ms", "threshold_voltage_mV"))

p_selected <- plot_parameters(c("passive_rin_MOhm", "passive_cm_nF","passive_tau_ms", "passive_A_mV","passive_C_mV","passive_dv_mV","passive_di_nA","passive_v_baseline_mV","passive_v_steady_mV","passive_i_baseline_nA","passive_i_steady_nA"))
p_selected+facetted_pos_scales(
  y = list(
    parameter == "half_width_ms" ~
      scale_y_continuous(limits = c(1, 7)),
    parameter == "ahp_latency_ms" ~
      scale_y_continuous(limits = c(0, 30)),
    parameter == "ahp_max_recovery_dvdt_mV_per_ms" ~
      scale_y_continuous(limits = c(0, 10)),
    parameter == "ahp_recovery_tau_ms" ~
      scale_y_continuous(limits = c(0, 1000)),
    parameter == "width_20_ms" ~
      scale_y_continuous(limits = c(0, 30)),
    parameter == "rise_time_ms" ~
      scale_y_continuous(limits = c(0, 10)),
    parameter == "rise_tau_10_90_ms" ~
      scale_y_continuous(limits = c(0, 5)),
    parameter == "rise_tau_20_80_ms" ~
      scale_y_continuous(limits = c(0, 5)),
    parameter == "sweep_isi_cv" ~
      scale_y_continuous(limits = c(0, 0.5)),
    parameter == "threshold_to_ahp_latency_ms" ~
      scale_y_continuous(limits = c(5, 50)),
    parameter == "isi_ms" ~
      scale_y_continuous(limits = c(0, 2000)),
    parameter == "decay_tau_90_10_ms" ~
      scale_y_continuous(limits = c(0, 3)),
    parameter == "rise_tau_50_90_ms" ~
      scale_y_continuous(limits = c(0, 5)),
    parameter == "rise_tau_20_80_ms" ~
      scale_y_continuous(limits = c(0, 15)),
    parameter == "time_to_half_rise_ms" ~
      scale_y_continuous(limits = c(0, 10)),
    parameter == "time_to_max_decay_ms" ~
      scale_y_continuous(limits = c(0, 10)),
    parameter == "amp_ratio_2_1" ~
      scale_y_continuous(limits = c(0.9, 1.2)),
    parameter == "amp_ratio_last_first" ~
      scale_y_continuous(limits = c(0.9, 1.2)),
    parameter == "isi_ratio_23_12" ~
      scale_y_continuous(limits = c(0.9, 1.5)),
    parameter == "isi_ratio_last_first" ~
      scale_y_continuous(limits = c(0.9, 1.5)),
    parameter == "resting_baseline_mV" ~
      scale_y_continuous(limits = c(-80, -30))
    
  ))

ggsave(
  paste0(data_dir,"selected_parameters.pdf"),
  p_selected,
  width = 10,
  height = 6
  )
"""

#3d plot
library(plotly)        # interactive 3D
#install.packages(c("plotly","scatterplot3d"))
vars3d <- c("passive_rin_MOhm", "half_width_ms", "decay_tau_90_50_ms")
dat3d <- dat %>%
  mutate(across(all_of(vars3d), as.numeric)) %>%
  filter(if_all(all_of(vars3d), ~ is.finite(.x))) %>%
  # optional sanity limits, consistent with your 2D panels
  filter(passive_rin_MOhm > 0,
         half_width_ms > 0, half_width_ms < 20) %>%
  mutate(hover = paste0(
    "condition: ", condition,
    "<br>file: ",   filename_label,
    "<br>Rin: ",    round(passive_rin_MOhm, 1), " MOhm",
    "<br>half-width: ", round(half_width_ms, 2), " ms",
    "<br>Decay tau: ",    round(decay_tau_90_50_ms, 1), " ms"
  ))

library(scatterplot3d)

# cell_id in natural order (cell2 before cell10) – reuses cell_order from the earlier fix
cell_lv <- dat3d %>%
  filter(!is.na(cell_id)) %>%
  distinct(cell_id, cell_order) %>%
  arrange(cell_order, cell_id) %>%
  pull(cell_id) %>% as.character()

dat3d <- dat3d %>%
  filter(!is.na(cell_id)) %>%
  mutate(cell_id = factor(cell_id, levels = cell_lv))


shape_pool <- c(16, 17, 15, 18, 8, 3, 4, 7, 9, 10, 12, 13, 14, 0, 1, 2, 5, 6)
shapes <- setNames(rep(shape_pool, length.out = length(cond_lv)), cond_lv)


###
# ---- alphabetical ordering for the 3D plot --------------------------
# conditions A -> Z
cond_lv <- sort(unique(as.character(dat3d$condition)))
dat3d <- dat3d %>%
  mutate(condition = factor(as.character(condition), levels = cond_lv))

# cells A -> Z  (instead of arrange(cell_order, cell_id))
cell_lv <- dat3d %>%
  filter(!is.na(cell_id)) %>%
  distinct(cell_id) %>%
  pull(cell_id) %>% as.character() %>% sort()

dat3d <- dat3d %>%
  filter(!is.na(cell_id)) %>%
  mutate(cell_id = factor(as.character(cell_id), levels = cell_lv))

n    <- length(cell_lv)
cols <- setNames(scales::hue_pal()(n), cell_lv)   # ggplot2 default discrete RGB hues
shapes <- setNames(rep(c(16, 17, 15, 18, 8, 3, 4, 7, 9, 10, 12, 13, 14),
                       length.out = length(cond_lv)), cond_lv)

cent_file <- dat3d %>%
  group_by(condition, filename_label) %>%
  summarise(
    across(all_of(vars3d), ~ median(.x, na.rm = TRUE)),
    cell_id = dplyr::first(cell_id),
    n_ap    = n(),
    .groups = "drop"
  ) %>%
  filter(n_ap >= 3) %>%
  arrange(condition, str_to_lower(filename_label), filename_label)  # A -> Z
# shorten filenames: strip the common prefix, then truncate
shorten_filename <- function(x, n = 12) {
  x <- as.character(x)
  if (length(x) > 1) {
    pre <- x[1]
    for (s in x[-1]) {
      i <- 1
      while (i <= min(nchar(pre), nchar(s)) && substr(pre, i, i) == substr(s, i, i)) i <- i + 1
      pre <- substr(pre, 1, i - 1)
    }
    if (nchar(pre) > 2) x <- substring(x, nchar(pre) + 1)
  }
  x <- str_remove(x, "^[_\\-.]+")
  str_trunc(x, n, ellipsis = "")
}

plot3d_files <- function(data = cent_file, angle = 25,
                         labels = FALSE, label_n = 12, label_cex = 0.45,
                         label_pos = 4, label_offset = 0.25,
                         pt_cex = 1.3, legend_cells = TRUE) {
  
  xr <- range(pretty(data$passive_rin_MOhm))
  yr <- range(pretty(data$half_width_ms))
  zr <- range(pretty(data$decay_tau_90_50_ms))
  rng <- function(t, r) t[t >= r[1] & t <= r[2]]
  xt <- rng(pretty(xr, 5), xr); yt <- rng(pretty(yr, 5), yr); zt <- rng(pretty(zr, 5), zr)
  
  s3d <- scatterplot3d(
    data$passive_rin_MOhm, data$half_width_ms, data$decay_tau_90_50_ms,
    xlim = xr, ylim = yr, zlim = zr,
    type = "n",
    axis = FALSE, grid = FALSE, box = FALSE,   # <- nothing built-in
    xlab = "", ylab = "", zlab = "",           # <- titles drawn manually
    angle = angle,
    mar = c(6, 6, 2, 8)
  )
  
  
  seg <- function(x1, y1, z1, x2, y2, z2, col = "grey85", lty = 1, lwd = 0.5) {
    p <- s3d$xyz.convert(x1, y1, z1); q <- s3d$xyz.convert(x2, y2, z2)
    segments(p$x, p$y, q$x, q$y, col = col, lty = lty, lwd = lwd, xpd = TRUE)
  }
  
  # grids on the three back planes
  for (x in xt) seg(x, yr[1], zr[1], x, yr[2], zr[1])
  for (y in yt) seg(xr[1], y, zr[1], xr[2], y, zr[1])
  for (x in xt) seg(x, yr[2], zr[1], x, yr[2], zr[2], lty = 3)
  for (z in zt) seg(xr[1], yr[2], z, xr[2], yr[2], z, lty = 3)
  for (y in yt) seg(xr[1], y, zr[1], xr[1], y, zr[2], lty = 3)
  for (z in zt) seg(xr[1], yr[1], z, xr[1], yr[2], z, lty = 3)
  
  # cube edges
  e <- "grey40"; w <- 0.8
  seg(xr[1],yr[1],zr[1], xr[2],yr[1],zr[1], e,1,w); seg(xr[2],yr[1],zr[1], xr[2],yr[2],zr[1], e,1,w)
  seg(xr[2],yr[2],zr[1], xr[1],yr[2],zr[1], e,1,w); seg(xr[1],yr[2],zr[1], xr[1],yr[1],zr[1], e,1,w)
  seg(xr[1],yr[2],zr[2], xr[2],yr[2],zr[2], e,1,w); seg(xr[1],yr[2],zr[1], xr[1],yr[2],zr[2], e,1,w)
  seg(xr[2],yr[2],zr[1], xr[2],yr[2],zr[2], e,1,w); seg(xr[1],yr[1],zr[2], xr[1],yr[2],zr[2], e,1,w)
  seg(xr[1],yr[1],zr[1], xr[1],yr[1],zr[2], e,1,w)
  
  # points
  s3d$points3d(data$passive_rin_MOhm, data$half_width_ms, data$decay_tau_90_50_ms,
               col = cols[as.character(data$cell_id)],
               pch = shapes[as.character(data$condition)], cex = pt_cex)
  
  # ---- optional point labels -------------------------------------------
  if (labels) {
    lp <- s3d$xyz.convert(data$passive_rin_MOhm, data$half_width_ms, data$decay_tau_90_50_ms)
    text(lp$x, lp$y, labels = shorten_filename(data$filename_label, n = label_n),
         pos = label_pos, offset = label_offset, cex = label_cex,
         col = "grey20", xpd = TRUE)
    # smarter, overlap-avoiding placement (install.packages("plotrix")):
    # plotrix::thigmophobe.labels(lp$x, lp$y,
    #   labels = shorten_filename(data$filename_label, n = label_n),
    #   cex = label_cex, col = "grey20", xpd = TRUE)
  }
  
  # ---- helpers ---------------------------------------------------------
  shift <- function(p, dx, dy) {          # offset a user-coord point by INCHES
    list(x = grconvertX(grconvertX(p$x, "user", "inches") + dx, "inches", "user"),
         y = grconvertY(grconvertY(p$y, "user", "inches") + dy, "inches", "user"))
  }
  sgm <- function(p, q, ...) { segments(p$x, p$y, q$x, q$y, xpd = TRUE, ...) }
  
  p0 <- s3d$xyz.convert(xr[2], yr[1], zr[1])
  p1 <- s3d$xyz.convert(xr[2], yr[2], zr[1])
  aa <- atan2(grconvertY(p1$y,"user","inches") - grconvertY(p0$y,"user","inches"),
              grconvertX(p1$x,"user","inches") - grconvertX(p0$x,"user","inches"))
  ux <- sin(aa); uy <- -cos(aa)          # outward normal of the depth axis
  tk <- 0.05; lb <- 0.11                 # tick length / tick-label gap (inches)
  
  ## X axis  = front bottom edge (y = ymin, z = zmin)
  for (v in xt) {
    p <- s3d$xyz.convert(v, yr[1], zr[1])
    sgm(p, shift(p, 0, -tk), lwd = 0.7)
    l <- shift(p, 0, -lb); text(l$x, l$y, v, cex = 0.6, adj = c(0.5, 1), xpd = TRUE)
  }
  m <- shift(s3d$xyz.convert(mean(xr), yr[1], zr[1]), 0, -0.38)
  text(m$x, m$y, "Rin (MOhm)", cex = 0.85, adj = c(0.5, 1), xpd = TRUE)
  
  ## Y axis  = right bottom edge (x = xmax, z = zmin)  -> half-width
  for (v in yt) {
    p <- s3d$xyz.convert(xr[2], v, zr[1])
    sgm(p, shift(p, tk*ux, tk*uy), lwd = 0.7)
    l <- shift(p, lb*ux, lb*uy); text(l$x, l$y, v, cex = 0.6, adj = c(0, 0.5), xpd = TRUE)
  }
  m <- shift(s3d$xyz.convert(xr[2], mean(yr), zr[1]), 0.45*ux, 0.45*uy)
  text(m$x, m$y, "AP half-width (ms)", srt = aa*180/pi, cex = 0.85, xpd = TRUE)
  
  ## Z axis  = left vertical edge (x = xmin, y = ymin)
  for (v in zt) {
    p <- s3d$xyz.convert(xr[1], yr[1], v)
    sgm(p, shift(p, -tk, 0), lwd = 0.7)
    l <- shift(p, -lb, 0); text(l$x, l$y, v, cex = 0.6, adj = c(1, 0.5), xpd = TRUE)
  }
  m <- shift(s3d$xyz.convert(xr[1], yr[1], mean(zr)), -0.45, 0)
  text(m$x, m$y, "Decay tau (ms)", srt = 90, cex = 0.85, xpd = TRUE)
  
  if (legend_cells) {
    present <- unique(as.character(data$cell_id)); present <- present[!is.na(present)]
    cu <- if (is.factor(data$cell_id)) levels(data$cell_id) else sort(present)
    cu <- cu[cu %in% present]          # alphabetical, empty levels dropped
    stopifnot(length(cu) > 0)
    
    u  <- par("usr")
    dx <- 0.1 * diff(u[1:2]); dy <- 0.12 * diff(u[3:4])
    legend(x = u[2] - dx, y = u[4] - dy, xjust = 1, yjust = 1,
           xpd = FALSE, bty = "n",
           legend = cu, col = unname(cols[cu]), pch = 16,
           cex = 0.55, ncol = 1, title = "cell_id")
  }
}
# install.packages(c("svglite", "ragg"))   # nicer SVG + antialiased PNG (both optional)

save3d <- function(file, width = 9, height = 8, dpi = 300, ...) {
  ext <- tolower(tools::file_ext(file))
  if (ext == "svg") {
    if (requireNamespace("svglite", quietly = TRUE))
      svglite::svglite(file, width = width, height = height)
    else grDevices::svg(file, width = width, height = height)
  } else if (ext == "png") {
    if (requireNamespace("ragg", quietly = TRUE))
      ragg::agg_png(file, width = width, height = height, units = "in", res = dpi)
    else png(file, width = width, height = height, units = "in", res = dpi)
  } else if (ext == "pdf") {
    pdf(file, width = width, height = height)
  } else stop("Unsupported extension: ", ext)
  
  on.exit(dev.off(), add = TRUE)
  plot3d_files(...)          # drawn INSIDE the device -> correct inch-based title
  invisible(file)
}

plot3d_files(labels = TRUE)

save3d(paste0(data_dir, "3d_per_file.svg"), labels = TRUE)      # vector, editable
save3d(paste0(data_dir, "3d_per_file.png"), labels = FALSE, dpi = 600)
save3d(paste0(data_dir, "3d_per_file_nolabels.svg"))            # clean version
