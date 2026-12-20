use spirv_builder::{Capability, SpirvBuilder};
mod qsa231;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let Some(dir) = std::env::var_os("ISKRA_QSA231_OUT") {
        return qsa231::build(std::path::Path::new(&dir));
    }
    let root = std::env::var_os("ISKRA_SHADER_SRC")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders"));
    eprintln!("Compiling {}", root.display());
    let separate = std::env::var_os("ISKRA_SHADER_DIR").map(std::path::PathBuf::from);
    let build = SpirvBuilder::new(&root, "spirv-unknown-vulkan1.2")
        .multimodule(separate.is_some())
        .capability(Capability::GroupNonUniform)
        .capability(Capability::GroupNonUniformArithmetic)
        .capability(Capability::GroupNonUniformShuffle)
        .capability(Capability::Float16)
        .capability(Capability::DotProduct)
        .capability(Capability::DotProductInput4x8BitPacked)
        .extension("SPV_KHR_integer_dot_product")
        .capability(Capability::CooperativeMatrixKHR)
        .capability(Capability::StorageBuffer16BitAccess)
        .extension("SPV_KHR_cooperative_matrix")
        .release(true)
        .build()?;
    if let Some(dir) = separate {
        let entries = build.module.unwrap_multi();
        if !entries.contains_key("main") || !entries.contains_key("weave_pair_down") {
            return Err("Missing required compute entry".into());
        }
        std::fs::create_dir_all(&dir)?;
        for (key, source) in entries {
            if key.is_empty() || !key.bytes().all(|x| x.is_ascii_alphanumeric() || x == b'_') {
                return Err(format!("Unsupported SPIR-V entry name {key}").into());
            }
            std::fs::copy(source, dir.join(format!("{key}.spv")))?;
        }
        eprintln!("Built {} compute modules", entries.len());
    } else {
        std::fs::copy(build.module.unwrap_single(), root.join("kernel.spv"))?;
    }
    Ok(())
}
