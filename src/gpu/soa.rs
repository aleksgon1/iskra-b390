//! Split the quantized values and scale fields without dequantizing them.
use super::*;

pub(super) fn pack(format: Format, src: &[u8], dst: &mut [u8]) -> Result<()> {
    let (bytes, fields): (usize, &[(usize, usize)]) = match format {
        Format::Q8_0 => (34, &[(2, 32), (0, 2)]),
        Format::Q6K => (210, &[(0, 192), (192, 16), (208, 2)]),
        _ => bail!("No planar layout for {format:?}"),
    };
    ensure!(src.len() == dst.len() && src.len().is_multiple_of(bytes));
    let count = src.len() / bytes;
    let mut offset = 0;
    for &(start, width) in fields {
        let end = offset + count * width;
        for (input, output) in src
            .chunks_exact(bytes)
            .zip(dst[offset..end].chunks_exact_mut(width))
        {
            output.copy_from_slice(&input[start..start + width]);
        }
        offset = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn planes_are_exact() {
        for (format, stride) in [(Format::Q8_0, 34), (Format::Q6K, 210)] {
            let bytes: Vec<u8> = (0..(stride * 11)).map(|x| (x * 47) as u8).collect();
            let mut packed = vec![0; bytes.len()];
            pack(format, &bytes, &mut packed).unwrap();
            for (i, b) in bytes.chunks_exact(stride).enumerate() {
                let end = (stride - 2) * 11 + 2 * i;
                if stride == 34 {
                    assert_eq!(b[..2], packed[end..end + 2]);
                    assert_eq!(b[2..], packed[32 * i..32 * (i + 1)]);
                } else {
                    assert_eq!(b[208..], packed[end..end + 2]);
                    assert_eq!(
                        b[192..208],
                        packed[192 * 11 + 16 * i..192 * 11 + 16 * (i + 1)]
                    );
                    assert_eq!(b[..192], packed[192 * i..192 * (i + 1)]);
                }
            }
        }
    }
}
