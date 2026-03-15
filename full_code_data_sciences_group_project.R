################################################################################
# Data Science Assignment 2 - Complete Coding
# Disclaimer: Write by Firdaus 
# Topic: kNN for Personal Loan Prediction
################################################################################

############################
# 1. LOAD PACKAGES
############################
# Install only if needed:
# install.packages("readxl")
# install.packages("caret")
# install.packages("class")
# install.packages("kknn")
# install.packages("ggplot2")

library(readxl)
library(caret)
library(class)
library(kknn)
library(ggplot2)

############################
# 2. LOAD DATA
############################
HypotheticalBank <- read_excel(
  "C:/Users/user/Desktop/SEM 5 UG/DATA SCIENCES/GROUP PROJECT/Group_Project.R/HypotheticalBank.xls",
  sheet = "Data",
  skip = 3
)

############################
# 3. RENAME COLUMNS
############################
names(HypotheticalBank) <- c(
  "id", "age", "experience", "income", "zip_code", "family",
  "ccavg", "education", "mortgage", "personal_loan",
  "securities_account", "cd_account", "online", "credit_card"
)

###############################
# 4. REMOVE UNNECESSARY COLUMNS
###############################
# ID is only an identifier
# ZIP code is not meaningful for distance-based kNN
HypotheticalBank <- HypotheticalBank[, !(names(HypotheticalBank) %in% c("id", "zip_code"))]

############################
# 5. CONVERT TARGET VARIABLE
############################
HypotheticalBank$personal_loan <- factor(
  HypotheticalBank$personal_loan,
  levels = c(0, 1),
  labels = c("No", "Yes")
)

############################
# 6. CHECK CLASS DISTRIBUTION
############################
table(HypotheticalBank$personal_loan)
prop.table(table(HypotheticalBank$personal_loan))

#########################################
# 7. VISUALIZATION - CLASS DISTRIBUTION
#########################################
ggplot(HypotheticalBank, aes(x = personal_loan)) +
  geom_bar(fill = "steelblue") +
  labs(
    title = "Distribution of Personal Loan Acceptance",
    x = "Personal Loan",
    y = "Count"
  ) +
  theme_minimal()

############################
# 8. SPLIT DATA (60/40)
############################
set.seed(123)

index <- createDataPartition(HypotheticalBank$personal_loan, p = 0.6, list = FALSE)[, 1]

train_data <- HypotheticalBank[index, ]
valid_data <- HypotheticalBank[-index, ]

dim(train_data)
dim(valid_data)

###################################
# 9. SEPARATE PREDICTORS AND TARGET
###################################
train_x <- train_data[, !(names(train_data) %in% "personal_loan")]
train_y <- train_data$personal_loan

valid_x <- valid_data[, !(names(valid_data) %in% "personal_loan")]
valid_y <- valid_data$personal_loan

############################
# 10. STANDARDIZE PREDICTORS
############################
train_x_scaled <- scale(train_x)

valid_x_scaled <- scale(
  valid_x,
  center = attr(train_x_scaled, "scaled:center"),
  scale = attr(train_x_scaled, "scaled:scale")
)

####################################
# 11. STANDARD kNN - TEST MULTIPLE k
####################################
k_values <- c(1, 3, 5, 7, 9, 11, 13)

results_knn <- data.frame(
  k = integer(),
  accuracy = numeric()
)

for (k in k_values) {
  pred <- knn(
    train = train_x_scaled,
    test = valid_x_scaled,
    cl = train_y,
    k = k
  )
  
  acc <- mean(pred == valid_y)
  
  results_knn <- rbind(
    results_knn,
    data.frame(k = k, accuracy = acc)
  )
}

results_knn

#################################################
# 12. VISUALIZATION - STANDARD kNN ACCURACY vs k
#################################################
ggplot(results_knn, aes(x = k, y = accuracy)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Standard kNN: Accuracy vs k",
    x = "k value",
    y = "Accuracy"
  )

#############################
# 13. BEST k FOR STANDARD kNN
#############################
best_k <- results_knn$k[which.max(results_knn$accuracy)]
best_k

best_knn_pred <- knn(
  train = train_x_scaled,
  test = valid_x_scaled,
  cl = train_y,
  k = best_k
)

############################################
# 14. CONFUSION MATRIX FOR BEST STANDARD kNN
############################################
cm_knn <- confusionMatrix(best_knn_pred, valid_y, positive = "Yes")
cm_knn

############################
# 15. WEIGHTED kNN
############################
train_scaled_df <- as.data.frame(train_x_scaled)
train_scaled_df$personal_loan <- train_y

valid_scaled_df <- as.data.frame(valid_x_scaled)
valid_scaled_df$personal_loan <- valid_y

results_weighted <- data.frame(
  k = integer(),
  accuracy = numeric()
)

for (k in k_values) {
  model_w <- kknn(
    personal_loan ~ .,
    train = train_scaled_df,
    test = valid_scaled_df,
    k = k,
    kernel = "triangular"
  )
  
  pred_w <- fitted(model_w)
  acc_w <- mean(pred_w == valid_y)
  
  results_weighted <- rbind(
    results_weighted,
    data.frame(k = k, accuracy = acc_w)
  )
}

results_weighted

############################
# 16. VISUALIZATION - WEIGHTED kNN ACCURACY vs k
############################
ggplot(results_weighted, aes(x = k, y = accuracy)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Weighted kNN: Accuracy vs k",
    x = "k value",
    y = "Accuracy"
  )

#############################
# 17. BEST k FOR WEIGHTED kNN
#############################
best_k_weighted <- results_weighted$k[which.max(results_weighted$accuracy)]
best_k_weighted

best_weighted_model <- kknn(
  personal_loan ~ .,
  train = train_scaled_df,
  test = valid_scaled_df,
  k = best_k_weighted,
  kernel = "triangular"
)

best_weighted_pred <- fitted(best_weighted_model)

############################################
# 18. CONFUSION MATRIX FOR BEST WEIGHTED kNN
############################################
# Make sure prediction is factor with same levels as actual
best_weighted_pred <- factor(best_weighted_pred, levels = levels(valid_y))

cm_weighted <- confusionMatrix(best_weighted_pred, valid_y, positive = "Yes")
cm_weighted

############################
# 19. COMPARE TWO METHODS
############################
comparison_table <- data.frame(
  Method = c("Standard kNN", "Weighted kNN"),
  Best_k = c(best_k, best_k_weighted),
  Accuracy = c(cm_knn$overall["Accuracy"], cm_weighted$overall["Accuracy"]),
  Precision = c(cm_knn$byClass["Pos Pred Value"], cm_weighted$byClass["Pos Pred Value"]),
  Recall = c(cm_knn$byClass["Sensitivity"], cm_weighted$byClass["Sensitivity"]),
  F1 = c(
    2 * (cm_knn$byClass["Pos Pred Value"] * cm_knn$byClass["Sensitivity"]) /
      (cm_knn$byClass["Pos Pred Value"] + cm_knn$byClass["Sensitivity"]),
    2 * (cm_weighted$byClass["Pos Pred Value"] * cm_weighted$byClass["Sensitivity"]) /
      (cm_weighted$byClass["Pos Pred Value"] + cm_weighted$byClass["Sensitivity"])
  )
)

comparison_table

#################################################
# 20. CROSS-VALIDATION (5-FOLD) FOR STANDARD kNN
#################################################
train_control <- trainControl(
  method = "cv",
  number = 5
)

cv_model <- train(
  personal_loan ~ .,
  data = train_data,
  method = "knn",
  preProcess = c("center", "scale"),
  trControl = train_control,
  tuneGrid = expand.grid(k = k_values)
)

cv_model
plot(cv_model)

##############################
# 21. OPTIONAL - SAVE RESULTS
##############################
write.csv(results_knn, "results_standard_knn.csv", row.names = FALSE)
write.csv(results_weighted, "results_weighted_knn.csv", row.names = FALSE)
write.csv(comparison_table, "comparison_table.csv", row.names = FALSE)

