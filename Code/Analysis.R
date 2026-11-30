csv_path <- "Experiment_results (1).csv"

if (!file.exists(csv_path)) {
  if (!interactive()) stop("Set csv_path to the location of the new CSV.")
  csv_path <- file.choose()
}
csv_path <- normalizePath(csv_path, winslash = "/", mustWork = TRUE)

sim <- read.csv(csv_path, colClasses = "character", check.names = FALSE)

required_cols <- c(
  "session_id", "experiment_id", "cell_id", "model_specification",
  "deposit_withdrawal_share_m1", "deposit_withdrawal_share_m2",
  "withdrawer_share_m1", "withdrawer_share_m2"
)

missing_cols <- setdiff(required_cols, names(sim))
if (length(missing_cols)) {
  stop("Missing columns: ", paste(missing_cols, collapse = ", "))
}
if (!nrow(sim)) stop("The CSV has no data rows.")

n_replicates <- nrow(unique(sim[c("session_id", "experiment_id")]))

cat("File loaded:", basename(csv_path), "\n")
cat("Rows:", nrow(sim), "\n")
cat("Simulation replicates:", n_replicates, "\n")
print(table(sim$cell_id))

models <- c("m1", "m2")
groups <- c("Retail", "Corporate")
cells <- c("retail_control", "retail_treatment",
           "corporate_control", "corporate_treatment")
outcomes <- c(
  deposit_withdrawal_share = "Share of initial deposits withdrawn",
  withdrawer_share = "Share of depositors who withdrew"
)

# Check that each replicate has exactly one row for each of the four cells.
id_cols <- c("session_id", "experiment_id", "cell_id")
if (anyNA(sim[id_cols]) || any(!nzchar(trimws(unlist(sim[id_cols]))))) {
  stop("Missing replicate or cell identifiers.")
}

config_cols <- intersect(
  c("model_specification", "sentiment_text_sha256",
    "sentiment_prompt_sha256", "valid_tweet_count"),
  names(sim)
)
if (nrow(unique(sim[config_cols])) != 1L) {
  stop("The CSV mixes simulation configurations.")
}
if (any(!sim$cell_id %in% cells)) stop("Unexpected cell_id in the CSV.")

rep_id <- paste(sim$session_id, sim$experiment_id, sep = "/")
replicates <- unique(rep_id)
n_rep <- length(replicates)
cell_counts <- table(rep_id, factor(sim$cell_id, levels = cells))

if (n_rep < 2L || any(cell_counts != 1L)) {
  stop("Expected at least two complete replicates, with one row per cell.")
}

cell_rows <- lapply(cells, function(cell) {
  idx <- which(sim$cell_id == cell)
  idx[match(replicates, rep_id[idx])]
})

# Convert outcome shares to numbers and check their range.
share_cols <- as.vector(outer(names(outcomes), models, paste, sep = "_"))
sim[share_cols] <- lapply(sim[share_cols], function(value) {
  suppressWarnings(as.numeric(value))
})

shares <- as.matrix(sim[share_cols])
if (any(!is.finite(shares) | shares < 0 | shares > 1)) {
  stop("Outcome shares must be numeric values between 0 and 1.")
}

# Compute a mean and a 95% t interval across simulation replicates.
contrast_ci <- function(value) {
  center <- mean(value)
  margin <- qt(0.975, df = n_rep - 1L) * sd(value) / sqrt(n_rep)
  c(mean = center, lower = center - margin, upper = center + margin)
}

# Compute Treatment minus Control in percentage points within each replicate.
results <- setNames(lapply(names(outcomes), function(outcome) {
  setNames(lapply(models, function(model) {
    column <- paste(outcome, model, sep = "_")
    shares_pct <- 100 * vapply(cell_rows, function(idx) {
      sim[[column]][idx]
    }, numeric(n_rep))

    retail <- shares_pct[, 2] - shares_pct[, 1]
    corporate <- shares_pct[, 4] - shares_pct[, 3]
    effects <- cbind(
      Retail = retail,
      Corporate = corporate,
      "Corporate minus Retail" = corporate - retail
    )

    list(
      levels = colMeans(shares_pct),
      effects = effects,
      stats = t(apply(effects, 2, contrast_ci))
    )
  }), models)
}), names(outcomes))

# Compare the Corporate minus Retail gap across formulas within each replicate.
gap_row <- "Corporate minus Retail"
gap_change <- lapply(results, function(outcome) {
  contrast_ci(outcome$m2$effects[, gap_row] - outcome$m1$effects[, gap_row])
})

gap_means <- t(vapply(results, function(outcome) {
  c(
    M1_pp = outcome$m1$stats[gap_row, "mean"],
    M2_pp = outcome$m2$stats[gap_row, "mean"]
  )
}, numeric(2)))

check <- cbind(gap_means, do.call(rbind, gap_change))
colnames(check) <- c("M1_pp", "M2_pp", "M2_minus_M1_pp", "CI_lower_pp", "CI_upper_pp")

cat("Corporate minus Retail gaps and paired changes (percentage points)\n")
print(round(check, 2))

draw_table_1 <- function() {
  grid::grid.newpage()
  x <- c(0.055, 0.49, 0.635, 0.775, 0.945)

  label <- function(value, x, y, size = 11, bold = FALSE, align = "left") {
    grid::grid.text(
      value, x, y, just = align,
      gp = grid::gpar(
        fontfamily = "serif", fontsize = size, col = "black",
        fontface = if (bold) "bold" else "plain"
      )
    )
  }

  rule <- function(y, width) {
    grid::grid.segments(
      0.045, y, 0.955, y,
      gp = grid::gpar(col = "black", lwd = width)
    )
  }

  draw_row <- function(values, y, bold = FALSE) {
    for (j in seq_along(x)) {
      label(values[j], x[j], y, bold = bold,
            align = if (j == 1L) "left" else "right")
    }
  }

  label(
    "Table 1. Simulated withdrawal outcomes under alternative threshold specifications",
    x[1], 0.950, size = 13, bold = TRUE
  )
  rule(0.903, 1.4)
  draw_row(
    c("Comparison", "Control (%)", "Treatment (%)", "Contrast (pp)", "95% CI (pp)"),
    0.872, bold = TRUE
  )
  rule(0.842, 0.65)

  for (i in seq_along(models)) {
    model <- models[i]
    panel_y <- c(0.810, 0.455)[i]

    label(
      sprintf("Panel %s. Threshold %s", LETTERS[i], toupper(model)),
      x[1], panel_y, size = 11.5, bold = TRUE
    )

    for (j in seq_along(outcomes)) {
      data <- results[[names(outcomes)[j]]][[model]]
      heading_y <- panel_y - c(0.043, 0.193)[j]
      label(outcomes[j], x[1], heading_y, size = 10.5, bold = TRUE)

      control <- c(sprintf("%.3f", data$levels[c(1, 3)]), "-")
      treatment <- c(sprintf("%.3f", data$levels[c(2, 4)]), "-")

      for (k in seq_len(nrow(data$stats))) {
        value <- data$stats[k, ]
        comparison <- rownames(data$stats)[k]

        draw_row(
          c(comparison, control[k], treatment[k],
            sprintf("%+.2f", value["mean"]),
            sprintf("%.2f to %.2f", value["lower"], value["upper"])),
          heading_y - 0.037 * k,
          bold = comparison == gap_row
        )
      }
    }
  }

  rule(0.122, 1.4)
  label(
    sprintf("Control and Treatment are means across %d simulation replicates. pp = percentage points.", n_rep),
    x[1], 0.094, size = 8.5
  )
  label(
    "Within each depositor type, the contrast is Treatment minus Control. Corporate minus Retail compares those contrasts.",
    x[1], 0.066, size = 8.5
  )
  label(
    "Confidence intervals are 95% t intervals across paired replicate-level contrasts.",
    x[1], 0.038, size = 8.5
  )
}

# Export the table next to the input CSV.
output_dir <- file.path(dirname(csv_path), "paper_output")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

table_png <- file.path(output_dir, "table_1_threshold_comparison.png")
table_svg <- file.path(output_dir, "table_1_threshold_comparison.svg")

png(table_png, width = 8.6, height = 6.1, units = "in", res = 600, bg = "white")
tryCatch(draw_table_1(), finally = invisible(dev.off()))

if (capabilities("cairo")) {
  svg(table_svg, width = 8.6, height = 6.1, bg = "white")
  tryCatch(draw_table_1(), finally = invisible(dev.off()))
}

# Show the table in RStudio and open the exported PNG.
draw_table_1()
preview_path <- normalizePath(table_png, winslash = "/", mustWork = TRUE)
message("Table 1 saved to ", preview_path)

if (interactive()) {
  if (.Platform$OS.type == "windows") {
    shell.exec(preview_path)
  } else {
    browseURL(paste0("file://", preview_path), encodeIfNeeded = TRUE)
  }
}

draw_figure_1 <- function() {
  deposit <- results$deposit_withdrawal_share
  rows <- c(Retail = 2, Corporate = 1)
  colors <- c(Retail = "#59738B", Corporate = "#087E77")
  ink <- "#142432"
  muted <- "#4D606D"

  # Use the same horizontal scale for both threshold specifications.
  limits <- range(0, unlist(lapply(deposit, function(model) {
    c(model$effects[, groups], model$stats[groups, ])
  })))
  if (diff(limits) == 0) limits <- c(-1, 1)
  ticks <- pretty(limits, n = 6)
  x_limits <- range(ticks) + c(-0.04, 0.04) * diff(range(ticks))

  # Offset dots vertically to make overlapping replicates visible.
  offset <- 0.24 * ((seq_len(n_rep) * 0.618034) %% 1 - 0.5)

  old_par <- par(
    mfrow = c(1, 2),
    mar = c(2.25, 5.4, 3.35, 0.8),
    oma = c(3.65, 0, 2.5, 0)
  )
  on.exit(par(old_par))

  for (i in seq_along(models)) {
    data <- deposit[[models[i]]]
    stats <- data$stats[groups, , drop = FALSE]
    mean_y <- rows - 0.16

    plot.new()
    plot.window(x_limits, c(0.5, 2.42), xaxs = "i", yaxs = "i")
    abline(v = ticks, col = "#E3EAEE")
    abline(v = 0, col = "#536675", lty = 2)

    for (group in groups) {
      points(
        data$effects[, group], rows[group] + 0.08 + offset,
        pch = 16, cex = 0.72,
        col = adjustcolor(colors[group], alpha.f = 0.44)
      )
    }

    has_interval <- stats[, "lower"] < stats[, "upper"]
    if (any(has_interval)) {
      arrows(
        stats[has_interval, "lower"], mean_y[has_interval],
        stats[has_interval, "upper"], mean_y[has_interval],
        code = 3, angle = 90, length = 0.055, lwd = 1.65, col = ink
      )
    }

    points(stats[, "mean"], mean_y, pch = 23, cex = 1.13,
           bg = colors[groups], col = ink)
    text(stats[, "mean"], mean_y - 0.22, sprintf("%+.2f pp", stats[, "mean"]),
         cex = 0.88, font = 2, col = ink)

    axis(1, at = ticks, cex.axis = 0.86, col = "#B4C2CB")
    axis(2, at = rows, labels = groups, las = 1, tick = FALSE,
         cex.axis = 0.93, font.axis = 2)

    mtext(sprintf("%s. Threshold %s", LETTERS[i], toupper(models[i])),
          side = 3, line = 1.83, adj = 0, font = 2, col = ink)

    gap <- data$stats[gap_row, "mean"]
    mtext(sprintf("Corporate minus Retail: %+.2f pp", gap),
          side = 3, line = 0.75, adj = 0, cex = 0.82, col = muted)
  }

  mtext("Figure 1. Exposure effect on the share of initial deposits withdrawn",
        side = 3, outer = TRUE, line = 0.7, adj = 0.055, font = 2, cex = 1.08)
  mtext(expression(bold("Treatment minus control") * " (percentage points)"),
        side = 1, outer = TRUE, line = 0.05)

  note <- sprintf(
    "Dots show individual replicates (n = %d). Diamonds and whiskers show means and 95%% CIs.",
    n_rep
  )
  mtext(note, side = 1, outer = TRUE, line = 1.55, adj = 0.055, cex = 0.74, col = muted)

  change <- gap_change$deposit_withdrawal_share
  change_note <- sprintf(
    "Change in the Corporate minus Retail gap (M2 minus M1): %+.2f pp (95%% CI %.2f to %.2f pp).",
    change["mean"], change["lower"], change["upper"]
  )
  mtext(change_note, side = 1, outer = TRUE, line = 2.6, adj = 0.055, cex = 0.74, col = muted)
}

# Export the figure next to the input CSV.
output_dir <- file.path(dirname(csv_path), "paper_output")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

figure_1_png <- file.path(output_dir, "figure_1_deposits_withdrawn.png")
figure_1_svg <- file.path(output_dir, "figure_1_deposits_withdrawn.svg")

png(figure_1_png, width = 9, height = 4.65, units = "in", res = 600, bg = "white")
tryCatch(draw_figure_1(), finally = invisible(dev.off()))

if (capabilities("cairo")) {
  svg(figure_1_svg, width = 9, height = 4.65, bg = "white")
  tryCatch(draw_figure_1(), finally = invisible(dev.off()))
}

# Show the figure in RStudio and open the exported PNG.
draw_figure_1()
preview_path <- normalizePath(figure_1_png, winslash = "/", mustWork = TRUE)
message("Figure 1 saved to ", preview_path)

if (interactive()) {
  if (.Platform$OS.type == "windows") {
    shell.exec(preview_path)
  } else {
    browseURL(paste0("file://", preview_path), encodeIfNeeded = TRUE)
  }
}

# Compute the amount per withdrawing depositor in each replicate and cell.
figure_2_cols <- as.vector(outer(
  c("total_withdrawal_amount", "withdrawer_count"), models, paste, sep = "_"
))
missing_cols <- setdiff(figure_2_cols, names(sim))
if (length(missing_cols)) {
  stop("Missing columns: ", paste(missing_cols, collapse = ", "))
}

withdrawal_amounts <- lapply(models, function(model) {
  total <- suppressWarnings(as.numeric(sim[[paste0("total_withdrawal_amount_", model)]]))
  count <- suppressWarnings(as.numeric(sim[[paste0("withdrawer_count_", model)]]))

  if (any(!is.finite(total) | total < 0 | !is.finite(count) | count < 0 |
          count %% 1 != 0 | (count == 0 & total > 0))) {
    stop("Invalid withdrawal amounts or counts for ", toupper(model), ".")
  }

  total / replace(count, count == 0, NA_real_)
})

draw_figure_2 <- function() {
  types <- c(retail = "Retail", corporate = "Corporate")
  divisors <- c(retail = 1000, corporate = 1000000)
  units <- c(retail = "Thousands", corporate = "Millions")
  colors <- c(retail = "#59738B", corporate = "#087E77")
  x <- c(1, 2.16, 3.72, 4.88)
  offset <- 0.30 * ((seq_len(n_rep) * 0.618034) %% 1 - 0.5)

  old_par <- par(
    mfrow = c(1, 2),
    mar = c(3.55, 3.9, 2.1, 0.9),
    oma = c(1.65, 0.3, 2.1, 0.3)
  )
  on.exit(par(old_par))

  for (type in names(types)) {
    group_cells <- paste(type, c("control", "treatment"), sep = "_")
    group_rows <- cell_rows[match(group_cells, cells)]

    amounts <- do.call(cbind, lapply(withdrawal_amounts, function(values) {
      vapply(group_rows, function(idx) values[idx], numeric(n_rep))
    })) / divisors[type]

    means <- colMeans(amounts, na.rm = TRUE)
    ticks <- pretty(c(0, 1.05 * max(0.01, amounts, na.rm = TRUE)), n = 5)

    plot.new()
    plot.window(c(0.5, 5.62), range(ticks), xaxs = "i", yaxs = "i")
    abline(h = ticks, col = "#E3EAEE")
    abline(v = mean(x[2:3]), col = "#CBD6DD", lty = 3)

    points(
      rep(x, each = n_rep) + rep(offset, length(x)),
      as.vector(amounts), pch = 16, cex = 0.7,
      col = adjustcolor(colors[type], alpha.f = 0.42)
    )
    points(x, means, pch = 23, cex = 1.25,
           bg = colors[type], col = "#142432")
    text(x + 0.19, means, sprintf("%.1f", means),
         pos = 4, offset = 0.05, cex = 0.84, font = 2, col = "#142432")

    axis(1, at = x, labels = rep(c("Control", "Treatment"), times = length(models)),
         tick = FALSE, cex.axis = 0.9)
    axis(2, at = ticks, las = 1, tick = FALSE,
         cex.axis = 0.84, col.axis = "#4D606D")
    mtext(toupper(models), side = 1, at = c(mean(x[1:2]), mean(x[3:4])),
          line = 1.95, font = 2, cex = 0.9)
    mtext(units[type], side = 2, line = 2.5, cex = 0.85, col = "#4D606D")
    title(main = types[type], adj = 0, font.main = 2, col.main = "#142432")
  }

  mtext("Figure 2. Average withdrawal amount among withdrawing depositors",
        side = 3, outer = TRUE, line = 0.45, adj = 0.035, font = 2, cex = 1.12)
  mtext("Each dot shows one replicate. Diamonds show means across replicates with withdrawals.",
        side = 1, outer = TRUE, line = 0.35, adj = 0.035, cex = 0.75, col = "#4D606D")
}

# Save the figure in paper_output next to the CSV.
output_dir <- file.path(dirname(csv_path), "paper_output")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

figure_2_png <- file.path(output_dir, "figure_2_amount_per_withdrawing_depositor.png")
figure_2_svg <- file.path(output_dir, "figure_2_amount_per_withdrawing_depositor.svg")

png(figure_2_png, width = 10, height = 4.8, units = "in", res = 600, bg = "white")
tryCatch(draw_figure_2(), finally = invisible(dev.off()))

if (capabilities("cairo")) {
  svg(figure_2_svg, width = 10, height = 4.8, bg = "white")
  tryCatch(draw_figure_2(), finally = invisible(dev.off()))
}

draw_figure_2()
preview_path <- normalizePath(figure_2_png, winslash = "/", mustWork = TRUE)
message("Figure 2 saved to ", preview_path)

if (interactive()) {
  if (.Platform$OS.type == "windows") {
    shell.exec(preview_path)
  } else {
    browseURL(paste0("file://", preview_path), encodeIfNeeded = TRUE)
  }
}

local({
  csv <- "Experiment_results-4.csv"
  if (!file.exists(csv) && interactive()) csv <- file.choose()
  if (!file.exists(csv)) stop("Set csv to the location of Experiment_results-4.csv.")
  csv <- normalizePath(csv, winslash = "/", mustWork = TRUE)
  data <- read.csv(csv, colClasses = "character", check.names = FALSE)

  scores <- c(mean = "Mean", log = "Logarithmic", exp = "Exponential")
  models <- c("m1", "m2")
  outcomes <- c(
    deposit_withdrawal_share = "Share of initial deposits withdrawn",
    withdrawer_share = "Share of depositors who withdrew"
  )
  cells <- c("retail_control", "retail_treatment",
             "corporate_control", "corporate_treatment")
  comparisons <- c("Retail", "Corporate", "Corporate minus Retail")

  # Validate the replicate, sentiment function, and exposure-group identifiers.
  share_cols <- as.vector(outer(names(outcomes), models, paste, sep = "_"))
  id_cols <- c("session_id", "experiment_id", "sentiment_function", "cell_id",
               "agent_seed", "exposure_seed")
  missing_cols <- setdiff(c(id_cols, share_cols), names(data))
  if (length(missing_cols)) {
    stop("Missing columns: ", paste(missing_cols, collapse = ", "))
  }
  if (!nrow(data) || anyDuplicated(names(data))) {
    stop("Expected data with unique column names.")
  }
  if (anyNA(data[id_cols]) || any(!nzchar(trimws(unlist(data[id_cols]))))) {
    stop("Missing replicate identifiers, seed values or group labels.")
  }

  rep_id <- paste(data$session_id, data$experiment_id, sep = "/")
  replicates <- unique(rep_id)
  n_rep <- length(replicates)
  cell_key <- paste(data$sentiment_function, data$cell_id, sep = "/")
  expected <- as.vector(outer(names(scores), cells, paste, sep = "/"))

  if (any(!cell_key %in% expected)) {
    stop("Unexpected sentiment function or cell_id.")
  }
  if (any(table(rep_id, factor(cell_key, levels = expected)) != 1L)) {
    stop("Expected one row per sentiment function and cell in each replicate.")
  }
  seed_pairs <- unique(data.frame(rep_id, data[c("agent_seed", "exposure_seed")]))
  if (nrow(seed_pairs) != n_rep) {
    stop("Agent or exposure seeds differ within a replicate.")
  }

  data[share_cols] <- lapply(data[share_cols], function(x) {
    suppressWarnings(as.numeric(x))
  })
  shares <- as.matrix(data[share_cols])
  if (any(!is.finite(shares) | shares < 0 | shares > 1)) {
    stop("Outcome shares must be numeric values between 0 and 1.")
  }

  # Match all four cells on replicate before taking treatment-control differences.
  row_key <- paste(rep_id, cell_key, sep = "/")
  rows_by_score <- lapply(names(scores), function(score) {
    vapply(cells, function(cell) {
      match(paste(replicates, score, cell, sep = "/"), row_key)
    }, integer(n_rep))
  })

  results <- lapply(models, function(model) {
    lapply(names(outcomes), function(outcome) {
      column <- paste(outcome, model, sep = "_")
      vapply(rows_by_score, function(idx) {
        values <- matrix(100 * data[[column]][idx], nrow = n_rep)
        retail <- values[, 2] - values[, 1]
        corporate <- values[, 4] - values[, 3]
        effects <- cbind(retail, corporate, corporate - retail)
        sprintf("%+.2f", colMeans(effects))
      }, character(3))
    })
  })

  draw_table <- function() {
    grid::grid.newpage()
    x <- c(0.055, 0.445, 0.645, 0.845)

    label <- function(value, x, y, size = 11, bold = FALSE, align = "left") {
      grid::grid.text(
        value, x, y, just = align,
        gp = grid::gpar(
          fontfamily = "serif", fontsize = size, col = "black",
          fontface = if (bold) "bold" else "plain"
        )
      )
    }

    rule <- function(y, width) {
      grid::grid.segments(0.045, y, 0.955, y, gp = grid::gpar(lwd = width))
    }

    label("Table A1. Exposure effects under alternative sentiment functions",
          x[1], 0.950, size = 13, bold = TRUE)
    rule(0.903, 1.4)
    label("Comparison", x[1], 0.872, bold = TRUE)
    label(unname(scores), x[-1], 0.872, bold = TRUE, align = "centre")
    rule(0.842, 0.65)

    for (i in seq_along(models)) {
      panel_y <- c(0.810, 0.455)[i]
      label(
        sprintf("Panel %s. Threshold %s", LETTERS[i], toupper(models[i])),
        x[1], panel_y, size = 11.5, bold = TRUE
      )

      for (j in seq_along(outcomes)) {
        heading_y <- panel_y - c(0.043, 0.193)[j]
        label(outcomes[j], x[1], heading_y, size = 10.5, bold = TRUE)

        for (k in seq_along(comparisons)) {
          y <- heading_y - 0.037 * k
          bold <- k == 3L
          label(comparisons[k], x[1], y, bold = bold)
          label(results[[i]][[j]][k, ], x[-1], y, bold = bold, align = "centre")
        }
      }
    }

    rule(0.122, 1.4)
    label(
      "Entries are mean treatment-minus-control contrasts in percentage points.",
      x[1], 0.094, size = 8.5
    )
    label(
      "Corporate minus Retail subtracts the retail contrast from the corporate contrast within each replicate.",
      x[1], 0.066, size = 8.5
    )
    label(
      sprintf("All specifications use the same %d simulation replicates. Mean is the baseline function.", n_rep),
      x[1], 0.038, size = 8.5
    )
  }

  # Export the appendix table next to the CSV.
  output_dir <- file.path(dirname(csv), "paper_output")
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  png_path <- file.path(output_dir, "table_a1_sentiment_comparison.png")
  svg_path <- file.path(output_dir, "table_a1_sentiment_comparison.svg")

  png(png_path, width = 8.6, height = 6.1, units = "in", res = 600, bg = "white")
  tryCatch(draw_table(), finally = invisible(dev.off()))

  if (capabilities("cairo")) {
    svg(svg_path, width = 8.6, height = 6.1, bg = "white")
    tryCatch(draw_table(), finally = invisible(dev.off()))
  }

  draw_table()
  preview_path <- normalizePath(png_path, winslash = "/", mustWork = TRUE)
  message("Table A1 saved to ", preview_path)

  if (interactive()) {
    if (.Platform$OS.type == "windows") {
      shell.exec(preview_path)
    } else {
      browseURL(paste0("file://", preview_path), encodeIfNeeded = TRUE)
    }
  }
})
