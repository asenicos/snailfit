# Phase Plot for Action Potentials - R Script

# Load required libraries
library(ggplot2)

# Read the CSV data into R
data <- read.csv("d://2020//snails//results//mean_pl1//Ctrl//2026_11_16_0001_mean_AP.csv ", header = FALSE, sep = ",", comment.char = "")

# Assign column names based on content analysis
colnames(data) <- c("time", "voltage")

# Check if we have enough data points to create a meaningful phase plot
if (nrow(data) < 2) {
  stop("Not enough data points for plotting. The file must contain at least two rows of time-voltage pairs.")
}

# Calculate the derivative (dV/dt) using finite differences
# We'll use a simple forward difference method since we don't have explicit time intervals in our dataset
# This assumes that each row represents consecutive time steps

# Extract time and voltage columns
time <- as.numeric(data$time)
voltage <- as.numeric(data$voltage)

# Calculate dV/dt (derivative) using finite differences
# We'll use a simple forward difference to approximate the derivative at each point
dV_dt <- diff(voltage) / diff(time)

# Create phase plot: membrane potential on x-axis, its derivative on y-axis
# This creates a phase space diagram showing voltage dynamics during action potentials

# Create phase plot: membrane potential on x-axis, its derivative on y-axis
phase_plot <- ggplot(data.frame(
  time = time,
  voltage = voltage,
  dV_dt = c(NA, dV_dt) # Changed to NA for proper alignment without duplicating the first value
), aes(x = voltage, y = dV_dt)) +
  geom_path(size = 1.5, color = "blue") +
  labs(title = "Phase Plot of Action Potential (Voltage vs. dV/dt)",
       x = "Membrane Voltage (mV)",
       y = "Derivative of Membrane Voltage (dV/dt)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

# Display the plot
print(phase_plot)

# Optional: Save the plot to a file if needed
# ggsave("phase_plot_ap.png", plot = phase_plot, width = 8, height = 6)
