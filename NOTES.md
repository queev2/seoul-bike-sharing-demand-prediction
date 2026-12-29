# NOTES
## A page dedicated to documenting design choices made while working on this project.
- added a basic directory tree for a structured work space
- using TARGET, FEATURES, META, CONTINOUS to differentiate between used constants as some features won't be used to train the model (e.g. META, only for context)
- removed entries with "Functioning Day = No" -> System was off, therefor 0 demand
- standardized and normalized column headers (removing spaces, units) to remove possible error sources
- use of periodic time (hour, weekday, month) -> ensure the distance between ever hour is the same (otherwise 23 -> 0 would have a distance of -23) | useful for linear models, neural networks and distance based models
- standardization of features to help gradient-boosting models make an accurate prediction
- the target variable "rented bike amount" is right-skewed and never negative, therefor use of log1p scale to smoothe out outliers -> needed for a valid prediction