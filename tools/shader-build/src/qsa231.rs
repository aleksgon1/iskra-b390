//! Keep the isolated experiment separate from the shipping module set.
use rspirv::binary::Assemble;
use rspirv::dr::{load_bytes, Instruction, Operand};
use rspirv::spirv::{Decoration, Op};
use spirv_builder::{Capability, SpirvBuilder};
use std::{fs, path::Path};

pub(super) fn build(out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/qsa231");
    let src = SpirvBuilder::new(root, "spirv-unknown-vulkan1.2")
        .capability(Capability::GroupNonUniform)
        .capability(Capability::GroupNonUniformShuffle)
        .release(true)
        .build()?;
    let mut module = load_bytes(fs::read(src.module.unwrap_single())?)?;
    // Preserve the host's separate multiply and add rounding. Without
    // NoContraction the Vulkan driver can legally substitute FMA here.
    let ids: Vec<_> = module
        .all_inst_iter()
        .filter(|i| matches!(i.class.opcode, Op::FAdd | Op::FMul | Op::VectorTimesScalar))
        .filter_map(|i| i.result_id)
        .collect();
    if ids.is_empty() {
        return Err("no QSA floating-point instructions".into());
    }
    for id in ids {
        module.annotations.push(Instruction::new(
            Op::Decorate,
            None,
            None,
            vec![
                Operand::IdRef(id),
                Operand::Decoration(Decoration::NoContraction),
            ],
        ));
    }
    fs::create_dir_all(out)?;
    let words: Vec<_> = module
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    fs::write(out.join("qsa_score231.spv"), words)?;
    Ok(())
}
