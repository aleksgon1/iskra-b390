//! One short-lived set of shader modules per pipeline build. Recording
//! and replay need only the finished pipelines, never the shader files.
use super::{ContextVk, shader, vk};
use anyhow::{Context, Result, ensure};
use ash::Device;
use std::{collections::HashMap, ffi::CString, io::Cursor, path::Path};

fn entry(kernel: &'static str) -> &'static str {
    // "main32" is a second pipeline for the same SPIR-V entry. In contrast
    // multi_mv32 really is a separate entry in the shader crate.
    if kernel == "main32" { "main" } else { kernel }
}

fn key(split: bool, kernel: &'static str) -> &'static str {
    if split || kernel == "qsa_score231" {
        entry(kernel)
    } else {
        ""
    }
}

// This optional program is embedded in the executable, so existing 227-module
// manifests and the snapshots keyed on them retain their original identity.
fn qsa231_code(_dir: Option<&Path>) -> Result<Vec<u32>> {
    // Only the separate shader benchmark can opt into a freshly built module.
    #[cfg(test)]
    if let Some(root) = _dir
        && root.join("qsa_score231.spv").is_file()
    {
        return split_code(root, "qsa_score231");
    }
    let bytes = include_bytes!("../../dist/qsa_score231.spv");
    Ok(ash::util::read_spv(&mut Cursor::new(&bytes[..]))?)
}

fn split_code(dir: &Path, name: &str) -> Result<Vec<u32>> {
    ensure!(
        !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'),
        "invalid shader entry {name:?}"
    );
    let path = dir.join(format!("{name}.spv"));
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let code = ash::util::read_spv(&mut Cursor::new(bytes))
        .with_context(|| format!("reading SPIR-V for {name} from {}", path.display()))?;
    ensure!(
        code.len() >= 5 && code[3] > 0 && code[4] == 0,
        "bad SPIR-V header in {}",
        path.display()
    );
    Ok(code)
}

pub(super) struct Modules<'a> {
    dev: &'a Device,
    split: bool,
    handles: HashMap<&'static str, vk::ShaderModule>,
}

impl Drop for Modules<'_> {
    fn drop(&mut self) {
        // Includes a partially loaded directory and failures in any worker.
        for module in self.handles.values() {
            unsafe { self.dev.destroy_shader_module(*module, None) };
        }
    }
}

impl<'a> Modules<'a> {
    pub(super) fn load(ctx: &'a ContextVk, kernels: &[&'static str], role: &str) -> Result<Self> {
        let dir = ctx.shader_dir.as_deref();
        let mut modules = Self {
            dev: &ctx.dev,
            split: dir.is_some(),
            handles: HashMap::with_capacity(if dir.is_some() { kernels.len() } else { 1 }),
        };
        for &kernel in kernels {
            let name = key(modules.split, kernel);
            if modules.handles.contains_key(name) {
                continue;
            }
            let code = match dir {
                _ if name == "qsa_score231" => qsa231_code(dir)?,
                Some(root) => split_code(root, name)?,
                None => shader()?,
            };
            let info = vk::ShaderModuleCreateInfo::default().code(&code);
            let handle = unsafe { ctx.dev.create_shader_module(&info, None) }
                .with_context(|| format!("creating {role} shader module for {kernel}"))?;
            modules.handles.insert(name, handle);
        }
        if modules.split {
            eprintln!(
                "Arc · {role} · отдельных модулей SPIR-V {}",
                modules.handles.len()
            );
        }
        Ok(modules)
    }

    pub(super) fn pipeline(
        &self,
        kernel: &'static str,
        width: u32,
        layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline> {
        let module = *self
            .handles
            .get(key(self.split, kernel))
            .with_context(|| format!("missing shader module for {kernel}"))?;
        let name = CString::new(entry(kernel))?;
        let mut sub = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(width);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&name)
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            .push_next(&mut sub);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        // No VkPipelineCache or allocator is shared between parallel workers.
        // Modules and layout outlive every call to create_compute_pipelines.
        unsafe {
            match self
                .dev
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            {
                Ok(handles) => Ok(handles[0]),
                Err((partial, error)) => {
                    for handle in partial {
                        if handle != vk::Pipeline::null() {
                            self.dev.destroy_pipeline(handle, None);
                        }
                    }
                    Err(error).with_context(|| format!("creating {kernel} SIMD{width} pipeline"))
                }
            }
        }
    }
}

#[test]
fn module_keys_preserve_real_entries_and_deduplicate_aliases() {
    use std::collections::HashSet;
    let names = ["main32", "multi_mv32", "main", "multi_mv", "main32"];
    let keys = |split| {
        names
            .map(|k| key(split, k))
            .into_iter()
            .collect::<HashSet<_>>()
    };
    assert_eq!(
        keys(true),
        HashSet::from(["main", "multi_mv", "multi_mv32"])
    );
    assert_eq!(keys(false), HashSet::from([""]));
    assert_eq!(key(false, "qsa_score231"), "qsa_score231");
    assert_eq!(qsa231_code(None).unwrap()[0], 0x07230203);
    for invalid in ["", "../main", "C:\\main", "main.spv", "a/b"] {
        assert!(split_code(Path::new("."), invalid).is_err());
    }
}
