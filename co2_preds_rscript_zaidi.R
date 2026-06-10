##########################################################
# CO2 Emissions Prediction Project
# HarvardX PH125.9x - Data Science Capstone (IDV)
# R script Submission by Khadija Zaidi
##########################################################

##########################################################
# PART 0: Install & Load Libraries 
##########################################################

if(!require(tidyverse))    install.packages("tidyverse")
if(!require(caret))        install.packages("caret")
if(!require(randomForest)) install.packages("randomForest")
if(!require(xgboost))      install.packages("xgboost")
if(!require(glmnet))       install.packages("glmnet")
if(!require(knitr))        install.packages("knitr")
if(!require(corrplot))     install.packages("corrplot")

library(tidyverse)
library(caret)
library(randomForest)
library(xgboost)
library(glmnet)
library(knitr)
library(corrplot)

##########################################################
# PART 1: Load Data from GitHub
##########################################################

url <- "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"

raw_data <- read_csv(url)

# Inspect ALL available column names so we can choose the right ones
cat("All columns in the dataset:\n")
print(colnames(raw_data))

# Check which energy/renewables columns actually exist
cat("\nEnergy-related columns available:\n")
print(colnames(raw_data)[str_detect(colnames(raw_data), "energy|renew|fossil|solar|wind|coal|oil|gas|electr")])


##########################################################
# PART 2: Data Cleaning & Feature Selection
##########################################################

# Core columns that should always exist
core_cols <- c(
  "country", "year",
  "co2_per_capita", # TARGET
  "gdp", "population",
  "energy_per_capita",      
  "coal_co2_per_capita",
  "oil_co2_per_capita",
  "gas_co2_per_capita",
  "cement_co2_per_capita",
  "share_global_co2",
  "trade_co2"
)

# Build final column selection
co2_data <- raw_data %>%
  select(core_cols) %>%
  filter(year >= 1990 & year <= 2022) %>%
  # Remove aggregated regions (OWID includes continents/world totals)
  filter(!str_detect(country, "World|Asia|Europe|Africa|America|income|OECD|Annex")) %>%
  filter(!is.na(co2_per_capita)) %>%
  mutate(gdp_per_capita = gdp / population) %>%
  drop_na(gdp_per_capita, energy_per_capita, coal_co2_per_capita)

cat("\nCleaned dataset dimensions:", dim(co2_data), "\n")
cat("Countries:", n_distinct(co2_data$country), "\n")
cat("Years:", min(co2_data$year), "to", max(co2_data$year), "\n")


##########################################################
#PART 3: Exploratory Data Analysis
##########################################################

# Distribution of target variable (co2 per capita)
co2_data %>%
  ggplot(aes(x = co2_per_capita)) +
  geom_histogram(bins = 50, fill = "steelblue", color = "white") +
  scale_x_log10() +
  labs(title = "Distribution of CO2 Emissions Per Capita (log scale)",
       x = "CO2 per capita (tonnes, log scale)", y = "Count") +
  theme_minimal()

# CO2 vs GDP per capita
co2_data %>%
  filter(year == 2022) %>%
  ggplot(aes(x = gdp_per_capita, y = co2_per_capita)) +
  geom_point(alpha = 0.6, color = "steelblue") +
  geom_smooth(method = "lm", color = "firebrick") +
  scale_x_log10() + scale_y_log10() +
  labs(title = "CO2 per Capita vs GDP per Capita (2022)",
       x = "GDP per capita (log)", y = "CO2 per capita (log)") +
  theme_minimal()


##########################################################
# PART 4: Prepare Modelling Dataset
##########################################################

# Build feature list
model_cols <- c(
  "co2_per_capita",
  "gdp_per_capita",
  "energy_per_capita",
  "coal_co2_per_capita",
  "oil_co2_per_capita",
  "gas_co2_per_capita",
  "cement_co2_per_capita",
  "share_global_co2", 
  "trade_co2",
  "year"
)

model_data <- co2_data %>%
  select(all_of(model_cols)) %>%
  drop_na()

cat("\nFinal modelling dataset:", dim(model_data), "\n")
cat("Features used:", paste(setdiff(model_cols, "co2_per_capita"), collapse = ", "), "\n")


##########################################################
# PART 5: Train / Test Split
#
# I am creating a final holdout test set to test the models at the end.
##########################################################

set.seed(42)

test_index <- createDataPartition(model_data$co2_per_capita, p = 0.2, list = FALSE)
# Test set contains 10% of data. 

train_set <- model_data[-test_index, ]
test_set  <- model_data[test_index, ]

cat("Training rows:", nrow(train_set), "\n")
cat("Test rows:    ", nrow(test_set), "\n")


##########################################################
# PART 6: RMSE Function
##########################################################

RMSE <- function(actual, predicted) {
  round(sqrt(mean((actual - predicted)^2)), digits = 5)
}

# Tibble to track model results
results <- tibble(Model = character(), RMSE = numeric())


##########################################################
# PART 7: Baseline Model: Mean Prediction
##########################################################

mean_prediction <- mean(train_set$co2_per_capita)
baseline_rmse   <- RMSE(test_set$co2_per_capita, mean_prediction)

results <- results %>%
  add_row(Model = "Baseline (Mean)", RMSE = baseline_rmse)

cat("Baseline RMSE:", baseline_rmse, "\n")

# Baseline RMSE is 7.5424


##########################################################
# PART 8: Model 1: Linear Regression
##########################################################

lm_model <- train(
  co2_per_capita ~ .,
  data      = train_set,
  method    = "lm",
  trControl = trainControl(method = "cv", number = 5)
)

lm_preds <- predict(lm_model, test_set)
lm_rmse  <- RMSE(test_set$co2_per_capita, lm_preds)

results <- results %>%
  add_row(Model = "Linear Regression", RMSE = lm_rmse)

cat("Linear Regression RMSE:", lm_rmse, "\n")

# Linear Regression RMSE is 0.31736


##########################################################
# PART 9: Model 2: Ridge / Lasso Regression (glmnet)
##########################################################

glmnet_model <- train(
  co2_per_capita ~ .,
  data      = train_set,
  method    = "glmnet",
  trControl = trainControl(method = "cv", number = 5),
  tuneGrid  = expand.grid(alpha  = c(0, 0.5, 1),
                          lambda = 10^seq(-4, 1, length = 20))
)

glmnet_preds <- predict(glmnet_model, test_set)
glmnet_rmse  <- RMSE(test_set$co2_per_capita, glmnet_preds)

results <- results %>%
  add_row(Model = "Ridge/Lasso (glmnet)", RMSE = glmnet_rmse)

cat("glmnet RMSE:", glmnet_rmse, "\n")

# Ridge / Lasso Regression is 0.33864


##########################################################
# PART 10: Model 3: Random Forest
##########################################################

rf_model <- train(
  co2_per_capita ~ .,
  data      = train_set,
  method    = "rf",
  trControl = trainControl(method = "cv", number = 5),
  tuneGrid  = data.frame(mtry = c(2, 4, 6)),
  ntree     = 200
)

rf_preds <- predict(rf_model, test_set)
rf_rmse  <- RMSE(test_set$co2_per_capita, rf_preds)

results <- results %>%
  add_row(Model = "Random Forest", RMSE = rf_rmse)

cat("Random Forest RMSE:", rf_rmse, "\n")

# Random Forest RMSE is 0.83565

# Feature importance
varImp(rf_model) %>% plot(main = "Random Forest - Variable Importance")
# Emission from gas are most important variable


##########################################################
# PART 11: Results Summary
##########################################################

results <- results %>%
  arrange(RMSE) %>%
  mutate(RMSE = round(RMSE, digits = 5))

cat("\n========== Model Comparison ==========\n")
kable(results, digits = 5, caption = "Model RMSE Comparison (Test Set)")

best_model <- results %>% slice(1)
cat("\nBest model:", best_model$Model, "| RMSE:", best_model$RMSE, "\n")


##########################################################
# PART 12: Visualize Predictions vs Actuals using Best Model
##########################################################
best_preds <- lm_preds  

tibble(actual    = test_set$co2_per_capita,
       predicted = best_preds) %>%
  ggplot(aes(x = predicted, y = actual)) +
  geom_point(alpha = 0.4, color = "steelblue") +
  geom_abline(slope = 1, intercept = 0, color = "firebrick", linetype = "dashed") +
  labs(title = "Predicted vs Actual CO2 per Capita",
       subtitle = paste("Best Model RMSE:", best_model$RMSE),
       y = "Actual CO2 per Capita", x = "Predicted CO2 per Capita") +
  theme_minimal()

## End of R script ##
