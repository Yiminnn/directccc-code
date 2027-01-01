D <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(!is.na(D), dir.exists(D))
O <- "inputs/raw"
dir.create(O, recursive = TRUE, showWarnings = FALSE)
for (f in list.files(D, pattern = "rds$")) { x <- readRDS(file.path(D, f)); x <- as.data.frame(x)[, c("ligand", "receptor")]
  write.csv(x, file.path(O, paste0("cccbank_", sub("\\.rds$", "", f), ".csv")), row.names = FALSE); cat(f, nrow(x), "\n") }
