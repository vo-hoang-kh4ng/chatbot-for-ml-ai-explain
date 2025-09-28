# Principal Component Analysis (PCA)

PCA is a dimensionality reduction technique that finds directions (principal components) maximizing variance in the data. 
Given a zero-mean data matrix X ∈ R^{n×d}, the sample covariance is S = (1/(n-1)) X^T X. 
Eigenvalues λ_i and eigenvectors v_i of S satisfy S v_i = λ_i v_i. 

- Eigenvalues measure explained variance along their corresponding eigenvectors.
- Sorting eigenvalues descending selects top-k components capturing the most variance.

Example: Suppose the top two eigenvalues are much larger than the rest; then projecting onto the first two eigenvectors preserves most information while reducing dimensions.
