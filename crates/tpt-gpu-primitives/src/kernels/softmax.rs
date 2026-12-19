//! Softmax Kernel Wrapper
//! y_i = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
//! Numerically stable; softmax is applied over the specified axis (default: last).
use crate::error::{TptpError, TptpResult};
use crate::kernel::{KernelConfig, KernelResult, PrimitiveKernel};
use crate::memory::{BufferFlags, DType, GpuBuffer};
use crate::vendor::VendorBackend;
use std::time::Instant;

/// Tunable parameters — map to `{{BLOCK_SIZE}}`, `{{BLOCK_SIZE_HALF}}` placeholders
/// in `tptir_softmax.mlir`.
#[derive(Debug, Clone)]
pub struct SoftmaxParams {
    pub block_size: u32,
    /// Axis to apply softmax over; -1 means the last dimension.
    pub dim: i32,
}

impl Default for SoftmaxParams {
    fn default() -> Self {
        SoftmaxParams {
            block_size: 256,
            dim: -1,
        }
    }
}

/// Softmax kernel handle
pub struct SoftmaxKernel {
    #[allow(dead_code)]
    config: KernelConfig,
    #[allow(dead_code)]
    vendor: VendorBackend,
    pub params: SoftmaxParams,
}

impl Default for SoftmaxKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftmaxKernel {
    pub fn new() -> Self {
        let vendor = VendorBackend::detect();
        let config = KernelConfig::new([256, 1, 1], [256, 1, 1]).with_shared_mem(4096);
        SoftmaxKernel {
            config,
            vendor,
            params: SoftmaxParams::default(),
        }
    }

    pub fn with_vendor(vendor: VendorBackend) -> Self {
        let config = KernelConfig::new([256, 1, 1], [256, 1, 1]).with_shared_mem(4096);
        SoftmaxKernel {
            config,
            vendor,
            params: SoftmaxParams::default(),
        }
    }

    pub fn with_params(mut self, params: SoftmaxParams) -> Self {
        self.params = params;
        self
    }

    pub fn with_config(mut self, config: KernelConfig) -> Self {
        self.config = config;
        self
    }

    /// Apply softmax to `input`. The tensor is treated as [batch, dim_size] where
    /// `dim_size` is the resolved softmax axis.
    pub fn execute(&self, input: &GpuBuffer<f32>) -> TptpResult<GpuBuffer<f32>> {
        self.execute_into(input, None)
    }

    /// Pool-friendly variant of [`SoftmaxKernel::execute`].
    ///
    /// When `out` is `Some(buf)`, `buf` (which must already have the same shape as
    /// `input`) is reused as the output and returned, avoiding a fresh allocation.
    pub fn execute_into(
        &self,
        input: &GpuBuffer<f32>,
        out: Option<GpuBuffer<f32>>,
    ) -> TptpResult<GpuBuffer<f32>> {
        if input.ndim() < 1 {
            return Err(TptpError::shape_error(
                "Softmax: input must be at least 1-D",
            ));
        }
        let ndim = input.ndim();
        let axis = if self.params.dim < 0 {
            (ndim as i32 + self.params.dim) as usize
        } else {
            self.params.dim as usize
        };
        if axis >= ndim {
            return Err(TptpError::shape_error("Softmax: dim out of range"));
        }
        let dim_size = input
            .dim(axis)
            .ok_or_else(|| TptpError::shape_error("Softmax: cannot determine dim_size"))?;
        // Layout: [outer, dim_size, inner] with `axis` as the middle dimension.
        let outer: usize = (0..axis).map(|d| input.dim(d).unwrap_or(1)).product();
        let inner: usize = ((axis + 1)..ndim)
            .map(|d| input.dim(d).unwrap_or(1))
            .product();
        let mut output = match out {
            Some(b) => {
                if b.shape() != input.shape() {
                    return Err(TptpError::ShapeError {
                        message: format!(
                            "out shape {} does not match input shape {}",
                            b.shape(),
                            input.shape()
                        ),
                        expected: Some(input.shape().to_string()),
                        got: Some(b.shape().to_string()),
                    });
                }
                b
            }
            None => GpuBuffer::new(input.shape().clone(), DType::F32, BufferFlags::STORAGE)?,
        };
        let t0 = Instant::now();
        self.tptir_softmax(input, &mut output, outer, dim_size, inner)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        log::debug!(
            "Softmax [{}x{}x{}] dim={} via TPTIR: {:.3}ms",
            outer,
            dim_size,
            inner,
            axis,
            elapsed_ms
        );
        Ok(output)
    }

    fn tptir_softmax(
        &self,
        input: &GpuBuffer<f32>,
        output: &mut GpuBuffer<f32>,
        outer: usize,
        dim_size: usize,
        inner: usize,
    ) -> TptpResult<()> {
        log::debug!(
            "TPTIR Softmax fallback: outer={}, dim_size={}, inner={}, block_size={}",
            outer,
            dim_size,
            inner,
            self.params.block_size
        );
        // Host fallback: numerically stable softmax along the middle dimension.
        let total = outer * dim_size * inner;
        let mut inp = vec![0.0f32; total];
        let n = inp.len().min(input.num_elements());
        input.copy_to_host(&mut inp[..n])?;
        let mut out = vec![0.0f32; total];
        for o in 0..outer {
            for i in 0..inner {
                let idx = |k: usize| (o * dim_size + k) * inner + i;
                let max_val = (0..dim_size)
                    .map(|k| inp[idx(k)])
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for k in 0..dim_size {
                    let e = (inp[idx(k)] - max_val).exp();
                    out[idx(k)] = e;
                    sum += e;
                }
                if sum > 0.0 {
                    for k in 0..dim_size {
                        out[idx(k)] /= sum;
                    }
                }
            }
        }
        output.copy_from_host(&out)?;
        Ok(())
    }
}

impl PrimitiveKernel for SoftmaxKernel {
    fn name(&self) -> &str {
        "softmax"
    }
    fn supported_dtypes(&self) -> &[DType] {
        &[DType::F32, DType::F16, DType::BF16]
    }
    fn can_execute(&self, inputs: &[&GpuBuffer<f32>]) -> bool {
        inputs.len() == 1 && inputs[0].ndim() >= 1
    }
    fn default_config(&self) -> KernelConfig {
        KernelConfig::new([256, 1, 1], [256, 1, 1]).with_shared_mem(4096)
    }
    fn execute(
        &self,
        inputs: &[&GpuBuffer<f32>],
        _output: &mut GpuBuffer<f32>,
        _config: &KernelConfig,
    ) -> TptpResult<KernelResult> {
        let t0 = Instant::now();
        let result = SoftmaxKernel::execute(self, inputs[0])?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(KernelResult {
            outputs: vec![result],
            execution_time_ms: Some(elapsed_ms),
            backend_used: "TPTIR".to_string(),
        })
    }
    fn execute_with_vendor(
        &self,
        inputs: &[&GpuBuffer<f32>],
        output: &mut GpuBuffer<f32>,
        _vendor: &VendorBackend,
        config: &KernelConfig,
    ) -> TptpResult<KernelResult> {
        PrimitiveKernel::execute(self, inputs, output, config)
    }
}

/// Convenience wrapper — softmax over the last dimension.
pub fn softmax(input: &GpuBuffer<f32>) -> TptpResult<GpuBuffer<f32>> {
    SoftmaxKernel::new().execute(input)
}

/// Convenience wrapper — softmax over an explicit axis.
pub fn softmax_dim(input: &GpuBuffer<f32>, dim: i32) -> TptpResult<GpuBuffer<f32>> {
    SoftmaxKernel::new()
        .with_params(SoftmaxParams {
            dim,
            ..SoftmaxParams::default()
        })
        .execute(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Shape;

    #[test]
    fn test_softmax_valid_2d() {
        let input =
            GpuBuffer::<f32>::new(Shape::dim2(4, 32), DType::F32, BufferFlags::STORAGE).unwrap();
        assert!(SoftmaxKernel::new().execute(&input).is_ok());
    }

    #[test]
    fn test_softmax_valid_1d() {
        let input =
            GpuBuffer::<f32>::new(Shape::new(&[128]), DType::F32, BufferFlags::STORAGE).unwrap();
        assert!(softmax(&input).is_ok());
    }

    #[test]
    fn test_softmax_explicit_dim() {
        let input =
            GpuBuffer::<f32>::new(Shape::dim2(8, 64), DType::F32, BufferFlags::STORAGE).unwrap();
        assert!(softmax_dim(&input, 1).is_ok());
        assert!(softmax_dim(&input, -1).is_ok());
    }

    #[test]
    fn test_softmax_dim_out_of_range() {
        let input =
            GpuBuffer::<f32>::new(Shape::dim2(4, 16), DType::F32, BufferFlags::STORAGE).unwrap();
        assert!(softmax_dim(&input, 5).is_err());
    }

    #[test]
    fn test_softmax_params_default() {
        let p = SoftmaxParams::default();
        assert_eq!(p.block_size, 256);
        assert_eq!(p.dim, -1);
    }
}

#[cfg(test)]
mod value_tests {
    use super::*;
    use crate::memory::Shape;

    fn buf(shape: Shape, data: &[f32]) -> GpuBuffer<f32> {
        let mut b = GpuBuffer::<f32>::new(shape, DType::F32, BufferFlags::STORAGE).unwrap();
        b.copy_from_host(data).unwrap();
        b
    }

    fn read(b: &GpuBuffer<f32>) -> Vec<f32> {
        let mut v = vec![0.0f32; b.num_elements()];
        b.copy_to_host(&mut v).unwrap();
        v
    }

    #[test]
    fn last_axis_matches_reference() {
        let x = buf(Shape::dim2(2, 3), &[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
        let y = read(&SoftmaxKernel::new().execute(&x).unwrap());
        let e = [1f32.exp(), 2f32.exp(), 3f32.exp()];
        let s: f32 = e.iter().sum();
        for k in 0..3 {
            assert!((y[k] - e[k] / s).abs() < 1e-5, "row 0 col {k}");
            assert!((y[3 + k] - 1.0 / 3.0).abs() < 1e-5, "row 1 col {k}");
        }
    }

    #[test]
    fn rows_sum_to_one_and_output_is_not_zero() {
        let x = buf(
            Shape::dim2(4, 8),
            &(0..32).map(|i| (i as f32) * 0.3 - 4.0).collect::<Vec<_>>(),
        );
        let y = read(&SoftmaxKernel::new().execute(&x).unwrap());
        for r in 0..4 {
            let sum: f32 = y[r * 8..(r + 1) * 8].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn non_last_axis_is_normalised_per_column() {
        // Shape [2, 2], softmax over dim 0: each column sums to 1.
        let x = buf(Shape::dim2(2, 2), &[0.0, 1.0, 0.0, 3.0]);
        let y = read(&softmax_dim(&x, 0).unwrap());
        assert!((y[0] + y[2] - 1.0).abs() < 1e-5);
        assert!((y[1] + y[3] - 1.0).abs() < 1e-5);
        assert!(y[3] > y[1]);
    }

    #[test]
    fn large_inputs_do_not_overflow() {
        let x = buf(Shape::new(&[3]), &[1000.0, 1000.0, -1000.0]);
        let y = read(&SoftmaxKernel::new().execute(&x).unwrap());
        assert!((y[0] - 0.5).abs() < 1e-5);
        assert!((y[1] - 0.5).abs() < 1e-5);
        assert!(y[2].abs() < 1e-6);
    }
}
