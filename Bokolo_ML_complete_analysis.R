# =============================================================================
# Comparison of Machine Learning Algorithms for Predicting Tape-Estimated Live
# Body Weight from Morphometric Traits in Bokolo Cattle
#
# Complete analysis script (final version used for the revised manuscript)
# Authors: Osaiyuwu O.H., Popoola I.I., Samuel G.D., Adeyemi-Kudaisi O.E.
# Repository: https://github.com/popoolaiyanu/Bokolo-Cattle-ML-Prediction
#
# HOW TO RUN
#   1. Put this script and Bokolo_ML.xlsx (raw data) in one folder.
#   2. Set that folder in the setwd() line below (use forward slashes).
#   3. Run section by section (Ctrl+Enter) or the whole file. The tuning steps
#      (sections 4, 7 and 8) take several minutes.
#   Sections 1 and 2 recreate the cleaned dataset (152 animals) from the raw file.
#   If you only have the cleaned file, skip section 1 and use:
#      dat <- read.csv("Bokolo_ML_clean_152.csv", check.names = TRUE)
#
# Tested with: R 4.5, caret 7.0-1, xgboost 1.7.8.1 (newer xgboost versions are
# not compatible with caret 7.0-1), glmnet, randomForest, kernlab, nnet, car.
# =============================================================================

# ---- 0. Packages and working folder -----------------------------------------
# install.packages(c("readxl", "dplyr", "caret", "car", "glmnet", "randomForest",
#                    "kernlab", "nnet", "ggplot2", "corrplot"))
# install.packages("remotes"); remotes::install_version("xgboost", "1.7.8.1")

setwd("C:/Users/DELL/OneDrive/Documents/ML/NEW ANALYSIS")   # change to your folder

library(readxl); library(dplyr)
library(caret); library(car)
library(glmnet); library(randomForest); library(kernlab); library(xgboost); library(nnet)
library(ggplot2); library(corrplot)

# ---- 1. Data audit and cleaning (raw file -> 152 animals) -------------------
raw <- read_excel("Bokolo_ML.xlsx")            # 177 records, 29 columns
# If Excel reports the file as locked, close Excel, or save a copy as .csv and use:
# raw <- read.csv("Bokolo_ML.csv", check.names = FALSE)
cat("Raw records:", nrow(raw), "\n")

drop_cols <- c("Breed", "Horn length", "scrotal circumference", "Udder diameter",
               "Horn tip separation ", "Horn base separation")   # breed + sparse/sex-specific
d <- raw %>% dplyr::select(-all_of(drop_cols)) %>%
  dplyr::rename(Rump.height = `Rump heigth`, Sex = sxe, BW = `Estimated body weight`,
                Distance.eyes.nose = `Distance btw eyes & nose`)
names(d) <- make.names(names(d))               # R-friendly names (Heart.girth etc.)

# 1a. Rump height and rump length entered in each other's columns (14 records)
sw <- which(d$Rump.length > 100 & d$Rump.height < 80)
cat("Records with swapped rump height/length:", length(sw), "\n")
tmp <- d$Rump.length[sw]; d$Rump.length[sw] <- d$Rump.height[sw]; d$Rump.height[sw] <- tmp

# 1b. Single typing errors, confirmed against the field records
d$Rump.length[which(d$Rump.length == 119)]       <- 40    # 119 -> 40
d$Fore.leg.length[which(d$Fore.leg.length == 36)] <- 86   # 36  -> 86
d$Ear.width[which(d$Ear.width == 140)]            <- 14   # 140 -> 14

# 1c. Exact duplicate records (identical in every variable): keep the first
cat("Duplicate records removed:", sum(duplicated(d)), "\n")
d <- d[!duplicated(d), ]
cat("Unique records:", nrow(d), "\n")               # expect 159

# 1d. Complete-case analysis (7 records with missing values)
cat("Records with missing values removed:", sum(!complete.cases(d)), "\n")
dat <- as.data.frame(d[complete.cases(d), ])
rownames(dat) <- NULL
write.csv(dat, "Bokolo_ML_clean_152.csv", row.names = FALSE)   # share this file

dim(dat)                                         # expect 152 23
table(dat$Sex)                                   # expect F 56, M 96
round(c(mean(dat$BW), sd(dat$BW)), 2)            # expect 238.73 110.33
range(dat$Rump.length)                           # expect 20 48

# Optional check: animals whose BW is far from the heart-girth line (kept after review)
fit_hg <- lm(BW ~ Heart.girth, data = dat)
flag <- data.frame(excel_row = seq_len(nrow(dat)) + 1, dat[, c("Heart.girth", "BW")],
                   z = rstandard(fit_hg))
print(round(flag[abs(flag$z) > 2.5, ], 1))
cat("R2 of BW ~ Heart.girth alone:", round(summary(fit_hg)$r.squared, 3), "\n")   # 0.649

# ---- 2. Descriptive statistics and correlations ------------------------------
dat$sex_num <- as.numeric(dat$Sex == "M")        # male = 1, female = 0
dat$Sex <- NULL

desc <- data.frame(
  Mean = sapply(dat, mean), SD = sapply(dat, sd),
  CV   = sapply(dat, function(x) 100 * sd(x) / mean(x)),
  Min  = sapply(dat, min),  Max = sapply(dat, max))
print(round(desc, 2))                            # Table 2
write.csv(round(desc, 2), "Table2_descriptives.csv")

cors <- sort(cor(dat)[, "BW"], decreasing = TRUE)
print(round(cors[names(cors) != "BW"], 3))       # correlations with BW

cm <- cor(dat[, setdiff(names(dat), c("BW", "sex_num"))])
cm[upper.tri(cm, diag = TRUE)] <- NA
hi <- which(abs(cm) > 0.80, arr.ind = TRUE)
print(data.frame(Trait1 = rownames(cm)[hi[, 1]], Trait2 = colnames(cm)[hi[, 2]],
                 r = round(cm[hi], 3)))          # 12 pairs with |r| > 0.80

# ---- 3. Multicollinearity, train/test split and CV folds ---------------------
print(round(sort(vif(lm(BW ~ ., data = dat)), decreasing = TRUE), 1))   # VIF

set.seed(123)                                    # split AFTER cleaning, stratified by sex
tr <- createDataPartition(factor(dat$sex_num), p = 0.8, list = FALSE)
train <- dat[tr, ];  test <- dat[-tr, ]
dim(train); dim(test)                            # 122 and 30
table(train$sex_num); table(test$sex_num)        # F/M: 45/77 and 11/19

set.seed(2026)
idx <- createMultiFolds(train$BW, k = 10, times = 5)   # same 50 resamples for every model
length(idx)

# R2 = 1 - SSE/SST (not caret's squared correlation)
sumfun <- function(data, lev = NULL, model = NULL) {
  o <- data$obs; p <- data$pred
  c(RMSE = sqrt(mean((o - p)^2)),
    R2   = 1 - sum((o - p)^2) / sum((o - mean(o))^2),
    MAE  = mean(abs(o - p)))
}
ctrl <- trainControl(method = "repeatedcv", number = 10, repeats = 5,
                     index = idx, savePredictions = "final", summaryFunction = sumfun)
save(dat, train, test, idx, ctrl, sumfun, file = "step3_setup.RData")
# To resume later: library(caret); load("step3_setup.RData")

# ---- 4. Fit the eight algorithms ---------------------------------------------
# fit_set() trains all eight models on one training set with the final tuning grids.
# Tuning combinations: MLR 1; ridge, lasso, elastic net 30 each; RF 7; SVM 24;
# XGBoost 36; ANN 20.
fit_set <- function(trn) {
  f <- function(...) { set.seed(42); train(BW ~ ., data = trn, trControl = ctrl, metric = "RMSE", ...) }
  lam <- 10^seq(-2, 2.5, length.out = 30); pp <- c("center", "scale")
  p <- ncol(trn) - 1                             # number of predictors (22; 21 without heart girth)
  out <- list()
  out$MLR        <- f(method = "lm")
  out$Ridge      <- f(method = "glmnet", preProcess = pp, tuneGrid = expand.grid(alpha = 0,   lambda = lam))
  out$Lasso      <- f(method = "glmnet", preProcess = pp, tuneGrid = expand.grid(alpha = 1,   lambda = lam))
  out$ElasticNet <- f(method = "glmnet", preProcess = pp, tuneGrid = expand.grid(alpha = 0.5, lambda = lam))
  out$RF         <- f(method = "rf", ntree = 500,
                      tuneGrid = data.frame(mtry = c(2, 4, 6, 8, 12, 16, p)))
  out$SVM        <- f(method = "svmRadial",
                      tuneGrid = expand.grid(sigma = c(0.005, 0.01, 0.02, 0.04),
                                             C = c(4, 8, 16, 32, 64, 128)))
  out$XGBoost    <- f(method = "xgbTree", verbosity = 0,
                      tuneGrid = expand.grid(nrounds = c(100, 200, 400, 600), max_depth = c(1, 2, 3),
                                             eta = c(0.02, 0.05, 0.1), gamma = 0, colsample_bytree = 0.8,
                                             min_child_weight = 1, subsample = 0.75))
  out$ANN        <- f(method = "nnet", preProcess = pp, linout = TRUE, trace = FALSE,
                      maxit = 500, MaxNWts = 5000,
                      tuneGrid = expand.grid(size = c(1, 2, 3, 5, 7), decay = c(0, 1e-4, 1e-2, 0.1)))
  out
}

report <- function(m, f) {                       # CV (mean, SD) and test result for one model
  cv  <- f$results[rownames(f$bestTune), ]
  tst <- sumfun(data.frame(obs = test$BW, pred = predict(f, test)))
  cat("\n", m, "\n  best tune:", paste(names(f$bestTune), unlist(f$bestTune), collapse = ", "),
      "\n  CV  RMSE", round(cv$RMSE, 2), "(SD", round(cv$RMSESD, 2), ")",
      " R2", round(cv$R2, 3), "(SD", round(cv$R2SD, 3), ")",
      " MAE", round(cv$MAE, 2), "(SD", round(cv$MAESD, 2), ")",
      "\n  TEST RMSE", round(tst["RMSE"], 2), " R2", round(tst["R2"], 3),
      " MAE", round(tst["MAE"], 2), "\n")
}

fits <- fit_set(train)                           # several minutes
for (m in names(fits)) report(m, fits[[m]])
sapply(fits, function(f) nrow(f$results))        # combinations tried
save(fits, file = "step4_fits.RData")

# Test animals with the largest Random Forest errors
tmp <- test; tmp$pred_RF <- predict(fits$RF, test); tmp$err <- tmp$BW - tmp$pred_RF
print(round(head(tmp[order(-abs(tmp$err)), c("BW", "pred_RF", "err", "Heart.girth", "Hip.height")], 8), 1))
cat("Share of test SSE from the 5 largest errors:",
    round(100 * sum(sort(tmp$err^2, decreasing = TRUE)[1:5]) / sum(tmp$err^2), 1), "%\n")   # 76.3

# ---- 5. Cross-validated comparison (Table 4) and paired tests -----------------
cvres <- do.call(rbind, lapply(names(fits), function(m) {
  r <- fits[[m]]$resample; r$Model <- m; r[order(r$Resample), ] }))

cvtab <- cvres %>% group_by(Model) %>%
  summarise(RMSE_mean = mean(RMSE), RMSE_SD = sd(RMSE),
            R2_mean = mean(R2), R2_SD = sd(R2),
            MAE_mean = mean(MAE), MAE_SD = sd(MAE), .groups = "drop") %>%
  arrange(RMSE_mean)
print(as.data.frame(cvtab), digits = 4)
write.csv(cvtab, "CV_summary_all_models.csv", row.names = FALSE)

# Corrected resampled t-test (Nadeau & Bengio, 2003) on RMSE, all pairs, Holm adjustment
mods <- names(fits); k <- 50; ratio <- 1/9       # test/train size ratio in 10-fold CV
get <- function(m) cvres$RMSE[cvres$Model == m]
pm <- matrix(NA, length(mods), length(mods), dimnames = list(mods, mods)); dm <- pm
for (a in mods) for (b in mods) if (a != b) {
  dlt <- get(a) - get(b)
  tt  <- mean(dlt) / sqrt((1/k + ratio) * var(dlt))
  pm[a, b] <- 2 * pt(-abs(tt), df = k - 1); dm[a, b] <- mean(dlt)
}
padj <- pm; padj[upper.tri(padj, diag = TRUE)] <- NA
padj[!is.na(padj)] <- p.adjust(padj[!is.na(padj)], method = "holm")
cat("\nMean RMSE difference (row minus column, kg):\n"); print(round(dm, 1))
cat("\nHolm-adjusted p-values (lower triangle):\n");     print(round(padj, 3))

# ---- 6. Test-set performance with bootstrap CIs (Table 5) ---------------------
yte <- test$BW
preds <- sapply(fits, function(f) predict(f, test))      # 30 x 8 matrix
nte <- length(yte)
pt_est <- t(sapply(colnames(preds), function(m) sumfun(data.frame(obs = yte, pred = preds[, m]))))

set.seed(99); B <- 2000
bidx <- replicate(B, sample.int(nte, nte, replace = TRUE))
boot <- lapply(colnames(preds), function(m)
  t(apply(bidx, 2, function(i) sumfun(data.frame(obs = yte[i], pred = preds[i, m])))))
names(boot) <- colnames(preds)

ci <- do.call(rbind, lapply(names(boot), function(m) {
  q <- apply(boot[[m]], 2, quantile, c(0.025, 0.975))
  data.frame(Model = m,
             RMSE = pt_est[m, "RMSE"], RMSE_lo = q[1, "RMSE"], RMSE_hi = q[2, "RMSE"],
             R2   = pt_est[m, "R2"],   R2_lo   = q[1, "R2"],   R2_hi   = q[2, "R2"],
             MAE  = pt_est[m, "MAE"],  MAE_lo  = q[1, "MAE"],  MAE_hi  = q[2, "MAE"]) }))
print(ci[order(ci$RMSE), ], digits = 4, row.names = FALSE)
write.csv(ci, "test_results_with_CI.csv", row.names = FALSE)

pdiff <- do.call(rbind, lapply(setdiff(names(boot), "RF"), function(m) {   # paired bootstrap vs RF
  dd <- boot[[m]][, "RMSE"] - boot[["RF"]][, "RMSE"]
  data.frame(Model = m, vs_RF_mean_diff = mean(dd), lo = quantile(dd, 0.025), hi = quantile(dd, 0.975)) }))
print(pdiff, digits = 3, row.names = FALSE)
cat("\nBest test RMSE as % of mean BW:", round(100 * min(ci$RMSE) / mean(dat$BW), 1), "%\n")   # 29.9

# ---- 7. Without heart girth (Table 6, upper part) ----------------------------
summ_set <- function(fs, tst) {
  do.call(rbind, lapply(names(fs), function(m) {
    f <- fs[[m]]; r <- f$resample; p <- predict(f, tst)
    t <- sumfun(data.frame(obs = tst$BW, pred = p))
    data.frame(Model = m, CV_RMSE = mean(r$RMSE), CV_RMSE_SD = sd(r$RMSE), CV_R2 = mean(r$R2),
               CV_MAE = mean(r$MAE), Test_RMSE = t["RMSE"], Test_R2 = t["R2"], Test_MAE = t["MAE"]) })) %>%
    arrange(CV_RMSE)
}
train_nohg <- train[, setdiff(names(train), "Heart.girth")]
test_nohg  <- test[,  setdiff(names(test),  "Heart.girth")]
fits_nohg  <- fit_set(train_nohg)                # same split and folds; several minutes

res_all  <- summ_set(fits, test)
res_nohg <- summ_set(fits_nohg, test_nohg)
cat("\nWITH heart girth:\n");    print(res_all,  digits = 4, row.names = FALSE)
cat("\nWITHOUT heart girth:\n"); print(res_nohg, digits = 4, row.names = FALSE)
write.csv(res_all,  "results_with_heart_girth.csv",    row.names = FALSE)
write.csv(res_nohg, "results_without_heart_girth.csv", row.names = FALSE)
save(fits, fits_nohg, file = "step6_fits.RData")

# ---- 8. Simple linear baselines (Table 6, lower part) -------------------------
base_specs <- list(
  HeartGirth_only    = BW ~ Heart.girth,
  HG_plus_BodyLength = BW ~ Heart.girth + Body.length,
  Top3_correlated    = BW ~ Rump.height + Heart.girth + Hind.leg.length)
fits_base <- lapply(base_specs, function(fm) {
  set.seed(42); train(fm, data = train, method = "lm", trControl = ctrl, metric = "RMSE") })
res_base <- summ_set(fits_base, test)
print(res_base, digits = 4, row.names = FALSE)
write.csv(res_base, "results_simple_baselines.csv", row.names = FALSE)
print(round(coef(fits_base$HeartGirth_only$finalModel), 3))   # BW = -321.13 + 4.38 x heart girth

# ---- 9. Variable importance (Table 7) ----------------------------------------
# 9a. Random Forest out-of-bag permutation importance (training animals)
set.seed(1)
rf_oob <- randomForest(BW ~ ., data = train, mtry = 6, ntree = 1000, importance = TRUE)
print(round(head(sort(importance(rf_oob, type = 1)[, 1], decreasing = TRUE), 10), 1))   # %IncMSE

# 9b. Permutation on the test set (100 shuffles); single traits or groups of traits
perm_imp <- function(f, nrep = 100, groups = NULL) {
  base <- sqrt(mean((test$BW - predict(f, test))^2)); set.seed(7)
  vars <- if (is.null(groups)) as.list(setdiff(names(test), "BW")) else groups
  names(vars) <- if (is.null(groups)) unlist(vars) else names(groups)
  res <- sapply(vars, function(v) replicate(nrep, {
    tp <- test; ord <- sample(nrow(tp)); tp[, v] <- tp[ord, v, drop = FALSE]
    sqrt(mean((test$BW - predict(f, tp))^2)) - base }))
  data.frame(Variable = names(vars), dRMSE = colMeans(res), SD = apply(res, 2, sd)) %>%
    arrange(desc(dRMSE))
}
for (m in c("RF", "XGBoost", "SVM")) {
  cat("\n", m, "- top 8 traits (increase in test RMSE, kg)\n")
  print(transform(head(perm_imp(fits[[m]]), 8), dRMSE = round(dRMSE, 2), SD = round(SD, 2)), row.names = FALSE)
}

# 9c. Grouped permutation: clusters of correlated traits shuffled together
groups <- list(
  Heights_and_legs = c("Hip.height", "Rump.height", "Height.at.withers", "Fore.leg.length", "Hind.leg.length"),
  Girth_and_length = c("Heart.girth", "Body.length", "Thoracic.length", "Neck.circumference", "Neck.length"),
  Head             = c("Head.length", "Head.width", "Distance.eyes.nose", "Ear.length", "Ear.width"),
  Rump_size        = c("Rump.length", "Rump.width"),
  Other            = c("Shoulder.width", "Cannon.circumference", "Tail.length", "Hump.length", "sex_num"))
gp <- do.call(rbind, lapply(c("RF", "XGBoost", "SVM"), function(m) {
  r <- perm_imp(fits[[m]], groups = groups); r$Model <- m; r }))
print(transform(gp, dRMSE = round(dRMSE, 2), SD = round(SD, 2)), row.names = FALSE)
write.csv(gp, "grouped_permutation_importance.csv", row.names = FALSE)

# ---- 10. Error by weight class (Table 8) and Figs. 4-5 -----------------------
oof <- do.call(rbind, lapply(names(fits), function(m) {      # out-of-fold predictions,
  a <- aggregate(cbind(pred, obs) ~ rowIndex, data = fits[[m]]$pred, FUN = mean)   # averaged over repeats
  a$Model <- m; a }))
oof$resid <- oof$obs - oof$pred
oof$class <- cut(oof$obs, breaks = c(0, 150, 250, 350, Inf), labels = c("<150", "150-250", "250-350", ">350"))
table(oof$class[oof$Model == "RF"])              # 31, 52, 27, 12

wc <- oof %>% group_by(Model, class) %>%
  summarise(n = n(), Bias_kg = mean(resid), RMSE = sqrt(mean(resid^2)), MAE = mean(abs(resid)), .groups = "drop")
print(as.data.frame(wc %>% filter(Model %in% c("RF", "SVM", "XGBoost", "MLR")) %>%
                      mutate(across(where(is.numeric), ~round(., 1)))))
write.csv(wc, "error_by_weight_class.csv", row.names = FALSE)

g4 <- ggplot(oof, aes(obs, pred)) + geom_point(alpha = .5, size = 1) +
  geom_abline(slope = 1, intercept = 0, colour = "red") +
  geom_smooth(method = "loess", se = FALSE, colour = "blue", linewidth = .6, formula = y ~ x) +
  facet_wrap(~Model, ncol = 4) + labs(x = "Observed BW (kg)", y = "Predicted BW (kg), out-of-fold") + theme_bw()
ggsave("Fig4_calibration_plot.png", g4, width = 11, height = 6, dpi = 300)

g5 <- ggplot(oof, aes(obs, resid)) + geom_point(alpha = .5, size = 1) +
  geom_hline(yintercept = 0, colour = "red") +
  geom_smooth(method = "loess", se = FALSE, colour = "blue", linewidth = .6, formula = y ~ x) +
  facet_wrap(~Model, ncol = 4) + labs(x = "Observed BW (kg)", y = "Residual: observed - predicted (kg)") + theme_bw()
ggsave("Fig5_residual_plot.png", g5, width = 11, height = 6, dpi = 300)

# ---- 11. Figures 1-3 ----------------------------------------------------------
# Fig. 1: correlation heatmap (21 traits + BW), scale 0 to 1
cm_all <- cor(dat[, setdiff(names(dat), "sex_num")])
cm2 <- cm_all; dimnames(cm2) <- lapply(dimnames(cm2), function(x) gsub("\\.", " ", x))
png("Fig1_correlation_heatmap.png", width = 3200, height = 3200, res = 300)
corrplot(cm2, method = "color", type = "lower", order = "hclust", is.corr = FALSE, col.lim = c(0, 1),
         col = colorRampPalette(c("white", "#B2182B"))(200),
         tl.col = "black", tl.cex = 0.8, tl.srt = 45, addCoef.col = "black", number.cex = 0.45, cl.cex = 0.8)
dev.off()

# Fig. 2: RMSE of the eight algorithms (A: cross-validation, B: test set)
cvp <- cvtab %>% transmute(Model, mean = RMSE_mean, lo = RMSE_mean - RMSE_SD, hi = RMSE_mean + RMSE_SD,
                           Panel = "A. Cross-validation, training set (mean \u00b1 SD of 50 resamples)")
tp  <- ci %>% transmute(Model, mean = RMSE, lo = RMSE_lo, hi = RMSE_hi,
                        Panel = "B. Independent test set, n = 30 (95% bootstrap CI)")
dd2 <- rbind(cvp, tp)
dd2$Model <- factor(dd2$Model, levels = cvtab$Model)           # same order as the CV ranking
g2 <- ggplot(dd2, aes(Model, mean)) +
  geom_col(fill = "grey75", width = 0.7) +
  geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.25) +
  facet_wrap(~Panel, ncol = 1) + labs(x = NULL, y = "RMSE (kg)") +
  theme_bw(base_size = 12) + theme(axis.text.x = element_text(angle = 30, hjust = 1))
ggsave("Fig2_performance.png", g2, width = 7.5, height = 7, dpi = 300)

# Fig. 3: grouped permutation importance
gp$Variable <- gsub("_", " ", gp$Variable)
gp$Variable <- factor(gp$Variable, levels = rev(c("Heights and legs", "Girth and length", "Other", "Head", "Rump size")))
g3 <- ggplot(gp, aes(Variable, dRMSE, fill = Model)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_errorbar(aes(ymin = dRMSE - SD, ymax = dRMSE + SD), position = position_dodge(width = 0.8), width = 0.25) +
  coord_flip() +
  scale_fill_manual(values = c(RF = "grey30", XGBoost = "grey60", SVM = "grey85")) +
  labs(x = NULL, y = "Increase in test-set RMSE when the cluster is permuted (kg)") +
  theme_bw(base_size = 12) + theme(legend.position = "bottom")
ggsave("Fig3_grouped_importance.png", g3, width = 7.5, height = 4.5, dpi = 300)

# ---- 12. Session information (for reproducibility) ---------------------------
sessionInfo()
