#include "rng.h"
#include "utils.h"
#include <random>
#include <vector>
#include <Rcpp.h>

// Adapted from SoftBART package
int sample_discrete(const std::vector<double> &probs, const int &k) {
  double u = R::unif_rand();
  double cdf = 0.0;
  for(int j = 0; j < k; j++) {
    cdf += probs[j];
    if (u < cdf) return(j);
  }
  return(k - 1);
}

int sample_discrete(const int &k) {
  double u = R::unif_rand();
  double probs = 1.0 / ((double) k);
  double cdf = 0.0;
  for(int j = 0; j < k; j++) {
    cdf += probs;
    if (u < cdf) return(j);
  }
  return(k - 1);
}

// Target to sample from in order to update the sigma prior
double target_sigma_prior(double &x, int &n, double ntrees, double &sum_log_lambda,
                          double &sum_lambda, double &s2_0) {
  double c0 = trigamma_inverse(x * x /  ntrees);
  double d0 = exp(R::digamma(c0));
  return n * c0 * log(d0) - n * lgamma(c0) + c0 * sum_log_lambda - d0 * sum_lambda - 0.5 * x*x / s2_0;
}


// Adapted from BART package
// [[Rcpp::export]]
double rtnorm(const double &mean, const double &sd, const double &a) {

  double ld, z;
  double tau = (a - mean) / sd;

  if (tau <= 0.0) {
    do {z = R::norm_rand();} while (z < tau);
  } else {
    // Optimal exponential rate parameter, see Robert (1995)
    ld = 0.5 * (tau + sqrt(tau*tau + 4.0));
    // Do rejection sampling
    do {
      z = R::exp_rand() / ld + tau;
    } while (R::unif_rand() > exp(-0.5 * pow(z - ld, 2.0)));
  }

  return z * sd + mean;
}

// Inverse transform method for Truncated normal at (a, b)
double rtnorm_ab(const double &mean, const double &sd, const double &a, const double &b) {
  double u = unif_rand();
  double p_low = R::pnorm5(a, mean, sd, 1, 0);
  double p = p_low + u * (R::pnorm5(b, mean, sd, 1, 0) - p_low);
  return R::qnorm5(p, mean, sd, 1, 0);
}



// RGN for Dirichlet_k[a] using the Gamma stochastic representation
// This is used in the sparse Dirichlet prior
std::vector<double> UpdateSplitProbs(const arma::uvec &m, const double &a,
                                     const int &p) {

  std::vector<double> out(p);
  double s = 0.0;
  double a_p = a / ((double) p);
  for (int j = 0; j < p; j++) {
    out[j] = R::rgamma(a_p + m[j], 1.0);
    s += out[j];
  }
  // Normalise
  for (int j = 0; j < p; ++j) {
    out[j] /= s;
  }
  // std::transform(out.begin(), out.end(), out.begin(),
  //                [s](double x) { return x / s; });
  return out;
}

// Update the \alpha parameter of Dirichlet in DART prior
double UpdateAlphaDirchlet(const std::vector<double> &alphas,
                           const std::vector<double> &log_posterior_alpha,
                           const double &sum_log_splitprobs,
                           const double &p, const int &k) {
  std::vector<double> probs(k, 0.0);
  for (int i = 0; i < k; i++) {
    probs[i] = log_posterior_alpha[i] + alphas[i] / p * sum_log_splitprobs;
  }
  double lse = log_sum_exp(probs);
  // Normalising the probabilities
  for (int i = 0; i < k; i++) probs[i] = exp(probs[i] - lse);

  return alphas[sample_discrete(probs, k)];
}

// RNG for multivariate Normal
// TODO: avoid transpose
arma::vec rmvnorm(int p, arma::mat &sigma_chol) {
  arma::rowvec ep = arma::randn<arma::rowvec>(p);
  return (ep * sigma_chol).t();
  // return sigma_chol * ep; // ?
}

// RNG for multivariate normal using only std and make use of lower triangle chol
void rmvnorm_chol(std::vector<double>& out,
                  const std::vector<double>& mean,
                  const std::vector<double>& L, int p) {
  std::vector<double> z(p);

  for (int j = 0; j < p; j++) z[j] = R::rnorm(0.0, 1.0);

  // Matrix multiplication using the fact that L is upper triangle
  double sum;
  for (int j = 0; j < p; j++) {
    sum = 0.0;
    for (int k = 0; k <= j; k++) sum += z[k] * L[k * p + j];
    out[j] = mean[j] + sum;
  }
}

void rmvnorm_chol2(std::vector<double>& out,
                   const std::vector<double>& L, int p) {
  std::vector<double> z(p);

  for (int j = 0; j < p; j++) z[j] = R::rnorm(0.0, 1.0);
  // Matrix multiplication using the fact that L is upper triangle
  double sum;
  for (int j = 0; j < p; j++) {
    sum = 0.0;
    for (int k = 0; k <= j; k++) sum += z[k] * L[k * p + j];
    out[j] = sum;
  }
}

// // [[Rcpp::export]]
// std::vector<double> rmvnorm_chol_22(
//                   const std::vector<double>& mean,
//                   const std::vector<double>& L, int p) {
//   std::vector<double> z(p);
//   std::vector<double> out(p);
//
//   for (int j = 0; j < p; j++) z[j] = R::rnorm(0.0, 1.0);
//
//   // Matrix multiplication using the fact that L is upper triangle
//   double sum;
//   for (int j = 0; j < p; j++) {
//     sum = 0.0;
//     for (int k = 0; k <= j; k++) sum += z[k] * L[k * p + j];
//     out[j] = mean[j] + sum;
//   }
//   return out;
// }
//
// // [[Rcpp::export]]
// std::vector<double> rmvnorm_chol_33(
//                   std::vector<double>& mean,
//                   arma::mat Sigma, int p) {
//   std::vector<double> z(p);
//   std::vector<double> out(p);
//
//   arma::mat S_chol = arma::chol(Sigma);
//   std::vector<double> L = mat_to_double_rowmajor(S_chol);
//
//   for (int j = 0; j < p; j++) z[j] = R::rnorm(0.0, 1.0);
//
//   // Matrix multiplication using the fact that L is upper triangle
//   double sum;
//   for (int j = 0; j < p; j++) {
//     sum = 0.0;
//     for (int k = 0; k <= j; k++) sum += z[k] * L[k * p + j];
//     out[j] = mean[j] + sum;
//   }
//   return out;
// }


std::vector<int> rzanimln(int n_trial, std::vector<double> &prob,
                          std::vector<double> &zeta,
                          std::vector<double> &chol_Sigma_V,
                          std::vector<double> &B) {

  int d = prob.size(), dm1 = d-1;
  std::vector<double> z(d, 1.0), v(dm1, 0.0), u(d, 0.0), vartheta(d, 0.0);
  std::vector<int> y(d, 0);

  // Simulate random effect v ~ N_{d-1}[0, Sigma_V]
  std::vector<double> m0(dm1, 0.0);
  rmvnorm_chol2(v, chol_Sigma_V, dm1);
  // Transform to u = Bv
  // double sum = 0.0;
  // Iterate rows first then columns
  for (int i=0; i < d; i++) {
    for (int j=0; j < dm1; j++) u[i] += v[j] * B[i*dm1 + j];
  }

  // Compute \vartheta_{ij} \propto theta_j*z_ij * e^{u_ij}
  double s = 0.0;
  for (int j = 0; j < d; j++) {
    z[j] = (double)R::rbinom(1, 1.0 - zeta[j]);
    vartheta[j] = prob[j] * z[j] * exp(u[j]);
    s += vartheta[j];
  }

  if (s == 0.0) return y;

  // Normalise
  for (int j=0; j < d; j++) vartheta[j] /= s;

  // Multinomial draw
  R::rmultinom(n_trial, vartheta.data(), d, y.data());

  return y;
}
