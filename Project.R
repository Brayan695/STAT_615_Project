
# Load Packages

library(car)
library(olsrr)
library(splines)
library(glmnet)
library(stats)
library(leaps)
library(dplyr)
library(corrplot)
library(lmridge)


# Load and Clean Data

cancer = read.csv("./cancer_reg.csv")

working_data = subset(cancer, select = c(
  target_deathrate, medincome, povertypercent, pctprivatecoverage,
  pctprivatecoveragealone, pctempprivcoverage, pctpubliccoverage, 
  pctpubliccoveragealone, medianage, pctbachdeg18_24, pctbachdeg25_over, 
  pctwhite, pctblack, pctasian, pctotherrace, studypercap
))

working_data = working_data %>%
  mutate(across(where(is.numeric), ~ ifelse(is.na(.), mean(., na.rm = TRUE), .)))


# Correlation Matrix

correlation = cor(working_data)
corrplot(correlation, method = "square", title = "Correlation Plot",
         mar = c(0,0,1,0))


# Full Model

full_mod = lm(target_deathrate ~ ., data = working_data)
summary(full_mod)
plot(full_mod)
crPlots(full_mod)
avPlots(full_mod)


# Transform Predictors

working_data$medianage = log(working_data$medianage)
working_data$pctbachdeg18_24 = sqrt(working_data$pctbachdeg18_24)
working_data$pctasian = sqrt(working_data$pctasian)
working_data$pctotherrace = sqrt(working_data$pctotherrace)
working_data$studypercap = sqrt(working_data$studypercap)

trans_full_mod = lm(target_deathrate ~ ., data = working_data)
summary(trans_full_mod)
plot(trans_full_mod)
crPlots(trans_full_mod)
avPlots(trans_full_mod)


# Box-Cox Transformation on Response

y = working_data$target_deathrate

if (any(y <= 0)) {
  shift = abs(min(y)) + 1e-6
  y = y + shift
} else shift = 0

lambdas = seq(-2, 2, 0.1)
y_dot = exp(mean(log(y)))
ssres = numeric(length(lambdas))

for (i in seq_along(lambdas)) {
  lambda = lambdas[i]
  if (lambda == 0) y_t = y_dot * log(y)
  else y_t = (y^lambda - 1) / (lambda * y_dot^(lambda - 1))
  regmod = lm(y_t ~ ., data = working_data[ , -1])
  ssres[i] = sum(regmod$residuals^2)
}

plot(lambdas, ssres, type = "b",
     xlab = expression(lambda), ylab = "Sum of Squared Errors",
     main = "Box-Cox Transformation Search")

best_lambda = lambdas[which.min(ssres)]
cat("Best lambda:", best_lambda, "(Shift applied:", shift, ")\n")

if (best_lambda == 0) y_bc = y_dot * log(y)
else y_bc = (y^best_lambda - 1) / (best_lambda * y_dot^(best_lambda - 1))


# Scale Predictors and Response

scaled_data = data.frame(scale(working_data[ , -1]))
scaled_response = scale(y_bc)

scaled_combined = data.frame(cbind(scaled_response, scaled_data))


# Scaled Full Model

final_mod = lm(scaled_response ~ ., data = scaled_combined)
summary(final_mod)
plot(final_mod)
crPlots(final_mod)
avPlots(final_mod)


# Ridge Regression

Xmat = as.matrix(final_mod$model[, -1])
evv = eigen(t(Xmat) %*% Xmat)$values
condition_number = max(evv) / min(evv)

lambda_seq = seq(0.01, 0.05, 0.01)
ridge = glmnet(Xmat, scaled_response, alpha = 0, lambda = lambda_seq)

plot(lambda_seq, rev(ridge$beta[1,]), type="l",
     ylim=c(min(ridge$beta), max(ridge$beta)))
for(i in 2:nrow(ridge$beta)) {
  points(lambda_seq, rev(ridge$beta[i,]), type="l")
}

ridge = glmnet(Xmat, scaled_response, alpha = 0, lambda = 0.05)
ridge_fv = as.vector(Xmat %*% ridge$beta) + ridge$a0


# All Possible Regressions

ydat = scaled_response
Xdat = scaled_combined[ , -1]

res_Cp = leaps(x = Xdat, y = ydat, method = "Cp", names = colnames(Xdat))
best_index = res_Cp$which[which(res_Cp$Cp == min(res_Cp$Cp)), ]

res_ar2 = leaps(Xdat, ydat, method="adjr2", names = colnames(Xdat))
best = which(res_ar2$adjr2 == max(res_ar2$adjr2))

selected_vars = names(which(res_ar2$which[best, ] == TRUE))

final_subset_formula = as.formula(
  paste("scaled_response ~", paste(selected_vars, collapse = " + "))
)

final_VS_model = lm(final_subset_formula, data = scaled_combined)
summary(final_VS_model)
plot(final_VS_model)
car::vif(final_VS_model)
crPlots(final_VS_model)
avPlots(final_VS_model)


# Forward Selection

baseline_forward = lm(scaled_response ~ 1, data = scaled_combined)

step(baseline_forward, direction="forward",
     scope = scaled_response ~ .)

forward = lm(formula = scaled_response ~ pctbachdeg25_over + povertypercent + 
               pctotherrace + pctempprivcoverage + pctpubliccoveragealone + 
               pctwhite + studypercap + pctasian + pctblack + pctprivatecoverage + 
               medincome, data = scaled_combined)


# Backward Selection

baseline_backward = lm(scaled_response ~ ., data = scaled_combined)
step(baseline_backward, direction='backward')

backward = lm(formula = scaled_response ~ povertypercent + pctprivatecoverage + 
                pctempprivcoverage + pctpubliccoveragealone + pctbachdeg25_over + 
                pctblack + pctasian + pctotherrace + studypercap, 
              data = scaled_combined)


# Stepwise Selection

baseline_step = lm(scaled_response ~ 1, data = scaled_combined)

step(baseline_step, direction="both",
     scope = scaled_response ~ .)

both = lm(formula = scaled_response ~ pctbachdeg25_over + povertypercent + 
            pctotherrace + pctempprivcoverage + pctpubliccoveragealone + 
            studypercap + pctasian + pctblack + pctprivatecoverage, 
          data = scaled_combined)


# Train/Test Split

set.seed(321)
idx = sample(1:nrow(scaled_combined), 0.7 * nrow(scaled_combined))
train_data = scaled_combined[idx, ]
test_data  = scaled_combined[-idx, ]


# Final Model Evaluation

preds = predict(both, newdata = test_data)
y_true = test_data$scaled_response

plot(
  1:length(y_true), y_true,
  ylim = range(c(y_true, preds)),
  pch = 16, col = "black",
  xlab = "Index", ylab = "Response",
  main = "Final Model Actual vs Predicted (Test Set)"
)

points(1:length(preds), preds, pch = 16, col = "red")

legend("topleft", legend = c("Actual", "Predicted"),
       col = c("black", "red"), pch = 16, bty = "n")

MSE_new = mean((y_true - preds)^2)
MSE_new

summary(both)$sigma
