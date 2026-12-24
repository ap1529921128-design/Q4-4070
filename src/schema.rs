//! Compile a bounded subset of JSON Schema to b13132 grammar rules.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

pub fn grammar(schema: &Value) -> Result<String> {
    let mut rules = Vec::new();
    compile(schema, 0, &mut rules)?;
    Ok(rules.join("\n"))
}

fn compile(schema: &Value, depth: usize, rules: &mut Vec<String>) -> Result<String> {
    ensure!(depth <= 8 && rules.len() < 128, "JSON Schema 太复杂");
    let fields = schema.as_object().context("缺少 JSON Schema 对象")?;
    let kind = schema["type"].as_str().context("缺少 schema.type")?;
    let index = rules.len();
    let name = if index == 0 {
        "root".to_owned()
    } else {
        format!("node{index}")
    };
    rules.push(String::new());
    let body = match kind {
        "array" if fields.contains_key("items") => {
            let child = compile(&schema["items"], depth + 1, rules)?;
            if fields.len() == 2 {
                format!("\"[\" ws ({child} (ws \",\" ws {child})*)? ws \"]\"")
            } else {
                let count = schema["minItems"]
                    .as_u64()
                    .context("定长数组需要 minItems")?;
                ensure!(
                    fields.len() == 4 && count <= 64 && schema["maxItems"].as_u64() == Some(count),
                    "定长数组需要相等的 minItems 和 maxItems，最大 64"
                );
                if count == 0 {
                    "\"[\" ws \"]\"".into()
                } else {
                    let entries = vec![child; count as usize].join(" ws \",\" ws ");
                    format!("\"[\" ws {entries} ws \"]\"")
                }
            }
        }
        "object" if fields.contains_key("properties") => {
            let properties = schema["properties"]
                .as_object()
                .context("properties 需要对象")?;
            let required = schema["required"]
                .as_array()
                .context("固定对象需声明 required")?;
            ensure!(
                fields.len() == 4
                    && properties.len() < 128
                    && schema["additionalProperties"] == false
                    && required.len() == properties.len()
                    && properties
                        .keys()
                        .all(|key| required.iter().any(|v| v == key)),
                "固定对象需列出全部必填字段并设置 additionalProperties 为 false"
            );
            let mut members = Vec::new();
            for (key, value) in properties {
                ensure!(key.len() <= 256, "JSON 字段名过长");
                // Escape the JSON string and then the surrounding grammar literal.
                let literal = serde_json::to_string(&serde_json::to_string(key)?)?;
                let child = compile(value, depth + 1, rules)?;
                members.push(format!("{literal} ws \":\" ws {child}"));
            }
            if members.is_empty() {
                "\"{\" ws \"}\"".into()
            } else {
                format!("\"{{\" ws {} ws \"}}\"", members.join(" ws \",\" ws "))
            }
        }
        "array" | "object" | "integer" | "number" | "boolean" | "string" | "null" => {
            ensure!(fields.len() == 1, "不支持的 JSON Schema 字段");
            kind.to_owned()
        }
        _ => bail!("不支持的 JSON 类型"),
    };
    rules[index] = format!("{name} ::= {body}");
    Ok(name)
}
