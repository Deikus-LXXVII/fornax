use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

type ModulePath = Vec<String>;
type Graph = BTreeMap<ModulePath, BTreeSet<ModulePath>>;

fn blank_comments_and_literals(source: &str) -> String {
    let characters: Vec<char> = source.chars().collect();
    let mut cleaned = String::with_capacity(source.len());
    let mut index = 0;
    while index < characters.len() {
        let next = characters.get(index + 1).copied();
        let previous_is_word = index > 0 && is_word(characters[index - 1]);
        let raw_prefix = usize::from(characters[index] == 'b' && next == Some('r'));
        let end = match characters[index] {
            '/' if next == Some('/') => find_from(&characters, index, |rest| rest[0] == '\n'),
            '/' if next == Some('*') => block_comment_end(&characters, index),
            '"' => quoted_end(&characters, index, '"'),
            'r' | 'b' if !previous_is_word => {
                raw_string_end(&characters, index + raw_prefix).unwrap_or(index)
            }
            '\'' if next == Some('\\') || characters.get(index + 2) == Some(&'\'') => {
                quoted_end(&characters, index, '\'')
            }
            _ => index,
        };
        if end == index {
            cleaned.push(characters[index]);
            index += 1;
        } else {
            cleaned.push(' ');
            index = end;
        }
    }
    cleaned
}

fn is_word(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn find_from(characters: &[char], start: usize, matches: impl Fn(&[char]) -> bool) -> usize {
    (start..characters.len())
        .find(|&position| matches(&characters[position..]))
        .unwrap_or(characters.len())
}

fn block_comment_end(characters: &[char], start: usize) -> usize {
    let mut depth = 0;
    let mut position = start;
    while position + 1 < characters.len() {
        match (characters[position], characters[position + 1]) {
            ('/', '*') => {
                depth += 1;
                position += 2;
            }
            ('*', '/') => {
                depth -= 1;
                position += 2;
                if depth == 0 {
                    return position;
                }
            }
            _ => position += 1,
        }
    }
    characters.len()
}

fn quoted_end(characters: &[char], start: usize, quote: char) -> usize {
    let mut position = start + 1;
    while position < characters.len() {
        if characters[position] == '\\' {
            position += 2;
        } else if characters[position] == quote {
            return position + 1;
        } else {
            position += 1;
        }
    }
    characters.len()
}

fn raw_string_end(characters: &[char], start: usize) -> Option<usize> {
    if characters.get(start) != Some(&'r') {
        return None;
    }
    let hashes = characters[start + 1..].iter().take_while(|&&character| character == '#').count();
    if characters.get(start + 1 + hashes) != Some(&'"') {
        return None;
    }
    let body = start + 2 + hashes;
    let closes = |rest: &[char]| {
        rest[0] == '"' && rest.len() > hashes && rest[1..=hashes].iter().all(|&character| character == '#')
    };
    Some((find_from(characters, body, closes) + 1 + hashes).min(characters.len()))
}

fn tokenize(source: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut previous_was_word = false;
    let cleaned = blank_comments_and_literals(source);
    let mut characters = cleaned.chars().peekable();
    while let Some(character) = characters.next() {
        let word = is_word(character);
        if word && previous_was_word {
            tokens.last_mut().unwrap().push(character);
        } else if character == ':' && characters.peek() == Some(&':') {
            characters.next();
            tokens.push("::".to_string());
        } else if !character.is_whitespace() {
            tokens.push(character.to_string());
        }
        previous_was_word = word;
    }
    tokens
}

fn matching_brace(tokens: &[String], open: usize) -> usize {
    let mut depth = 0;
    for (offset, token) in tokens[open..].iter().enumerate() {
        match token.as_str() {
            "{" => depth += 1,
            "}" => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return open + offset;
        }
    }
    tokens.len()
}

fn collect_use_tree(tokens: &[String], prefix: &[String], paths: &mut Vec<ModulePath>) -> usize {
    let mut path = prefix.to_vec();
    let mut index = 0;
    while index < tokens.len() {
        if tokens[index] == "{" {
            let end = matching_brace(tokens, index).min(tokens.len());
            let mut position = index + 1;
            while position < end {
                position += collect_use_tree(&tokens[position..end], &path, paths) + 1;
            }
            return end + 1;
        }
        if !tokens[index].chars().all(is_word) {
            break;
        }
        path.push(tokens[index].clone());
        index += 1;
        if tokens.get(index).map(String::as_str) != Some("::") {
            break;
        }
        index += 1;
    }
    paths.push(path);
    while index < tokens.len() && tokens[index] != "," {
        index += 1;
    }
    index
}

fn is_test_only(tokens_before_item: &[String]) -> bool {
    let item_start = tokens_before_item
        .iter()
        .rposition(|token| matches!(token.as_str(), ";" | "{" | "}"))
        .map_or(0, |position| position + 1);
    let attributes = tokens_before_item[item_start..].concat();
    attributes.contains("#[cfg(test)]") || attributes.contains("#[cfg(all(test,")
}

fn referenced_paths(module: &ModulePath, source: &str) -> Vec<ModulePath> {
    let tokens = tokenize(source);
    let mut paths = Vec::new();
    let mut scope = module.clone();
    let mut inline_modules: Vec<usize> = Vec::new();
    let mut index = 0;
    while index < tokens.len() {
        inline_modules.retain(|&end| {
            let open = index < end;
            if !open {
                scope.pop();
            }
            open
        });
        let is_inline_module = tokens[index] == "mod" && tokens.get(index + 2).is_some_and(|token| token == "{");
        if is_inline_module {
            let end = matching_brace(&tokens, index + 2);
            if is_test_only(&tokens[..index]) {
                index = end + 1;
            } else {
                scope.push(tokens[index + 1].clone());
                inline_modules.push(end);
                index += 3;
            }
            continue;
        }
        let starts_path = tokens.get(index + 1).is_some_and(|token| token == "::")
            && (index == 0 || tokens[index - 1] != "::");
        if starts_path && matches!(tokens[index].as_str(), "crate" | "super" | "self") {
            let mut base = match tokens[index].as_str() {
                "crate" => Vec::new(),
                "super" => scope[..scope.len().saturating_sub(1)].to_vec(),
                _ => scope.clone(),
            };
            index += 2;
            while tokens.get(index).is_some_and(|token| token == "super") {
                base.pop();
                index += 2;
            }
            if index < tokens.len() {
                collect_use_tree(&tokens[index..], &base, &mut paths);
            }
        }
        index += 1;
    }
    paths
}

fn dependency_graph(sources: &BTreeMap<ModulePath, String>) -> Graph {
    sources
        .iter()
        .map(|(module, source)| {
            let targets = referenced_paths(module, source)
                .into_iter()
                .filter_map(|path| {
                    (1..=path.len())
                        .rev()
                        .map(|length| path[..length].to_vec())
                        .find(|candidate| sources.contains_key(candidate))
                })
                .filter(|target| !module.starts_with(target))
                .collect();
            (module.clone(), targets)
        })
        .collect()
}

fn reachable(graph: &Graph, start: &ModulePath) -> BTreeSet<ModulePath> {
    let mut seen = BTreeSet::new();
    let mut pending: Vec<&ModulePath> = graph[start].iter().collect();
    while let Some(module) = pending.pop() {
        if seen.insert(module.clone()) {
            pending.extend(&graph[module]);
        }
    }
    seen
}

fn cycle_edges(graph: &Graph) -> Vec<String> {
    let reach: BTreeMap<_, _> = graph.keys().map(|module| (module, reachable(graph, module))).collect();
    graph
        .iter()
        .flat_map(|(module, targets)| targets.iter().map(move |target| (module, target)))
        .filter(|(module, target)| reach[target].contains(*module))
        .map(|(module, target)| format!("{} -> {}", module.join("::"), target.join("::")))
        .collect()
}

fn read_modules(root: &Path, directory: &Path, sources: &mut BTreeMap<ModulePath, String>) {
    for entry in fs::read_dir(directory).unwrap() {
        let path: PathBuf = entry.unwrap().path();
        if path.is_dir() {
            read_modules(root, &path, sources);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            let relative = path.strip_prefix(root).unwrap().with_extension("");
            let mut module: ModulePath =
                relative.iter().map(|part| part.to_string_lossy().into_owned()).collect();
            if module.last().is_some_and(|name| name == "mod") {
                module.pop();
            }
            let is_crate_root = module.len() == 1 && matches!(module[0].as_str(), "main" | "lib");
            let is_extra_binary = module.len() > 1 && module[0] == "bin";
            if !is_crate_root && !is_extra_binary {
                sources.insert(module, fs::read_to_string(&path).unwrap());
            }
        }
    }
}

fn graph_of(modules: &[(&str, &str)]) -> Graph {
    let sources = modules
        .iter()
        .map(|(name, source)| (name.split("::").map(str::to_string).collect(), (*source).to_string()))
        .collect();
    dependency_graph(&sources)
}

#[test]
fn source_modules_form_layers_without_cycles() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut sources = BTreeMap::new();
    read_modules(&root, &root, &mut sources);
    let graph = dependency_graph(&sources);
    assert!(graph.values().any(|targets| !targets.is_empty()), "no module references found");
    let cycles = cycle_edges(&graph);
    assert!(
        cycles.is_empty(),
        "modules depend on each other in a cycle; move the shared item to a lower module:\n{}",
        cycles.join("\n")
    );
}

#[test]
fn cycle_detection_follows_grouped_imports_and_inline_paths() {
    let graph = graph_of(&[
        ("store", "use crate::{config::Config, delivery::{self, Artifact}};"),
        ("delivery", "fn run() { crate::engine::start(); }"),
        ("engine", "use super::store::Store;"),
        ("config", ""),
    ]);
    assert_eq!(cycle_edges(&graph), ["delivery -> engine", "engine -> store", "store -> delivery"]);
}

#[test]
fn cycle_detection_resolves_nested_modules_and_inline_scopes() {
    let graph = graph_of(&[
        ("server::store", "mod rows { use super::super::catalog::Row; }"),
        ("server::catalog", "use super::store::Store;"),
        ("server", "pub mod store; pub mod catalog;"),
    ]);
    assert_eq!(
        cycle_edges(&graph),
        ["server::catalog -> server::store", "server::store -> server::catalog"]
    );
}

#[test]
fn cycle_detection_ignores_comments_literals_and_unit_tests() {
    let graph = graph_of(&[
        (
            "store",
            r##"// crate::engine::A
            /* crate::engine::B */
            const TEXT: &str = "crate::engine::C";
            const RAW: &str = r#"crate::engine::"D""#;
            const QUOTE: char = '"';
            #[cfg(test)]
            mod tests { use crate::engine::E; }
            #[cfg(all(test, unix))]
            #[allow(dead_code)]
            pub(crate) mod unix_tests { use crate::engine::F; }"##,
        ),
        ("engine", "use crate::store::Store; fn borrow<'a>(value: &'a str) -> &'a str { value }"),
    ]);
    assert!(cycle_edges(&graph).is_empty());
    assert_eq!(graph[&vec!["engine".to_string()]].len(), 1);
}

#[test]
fn a_nested_module_may_use_the_module_that_contains_it() {
    let graph = graph_of(&[
        ("server", "pub mod store; use crate::server::store::Store;"),
        ("server::store", "use super::Config; use crate::server::Port;"),
    ]);
    assert!(cycle_edges(&graph).is_empty());
}

#[test]
fn production_modules_after_a_test_module_still_count() {
    let graph = graph_of(&[
        ("store", "#[cfg(test)] mod tests { fn check() {} } mod rows { use crate::engine::Row; }"),
        ("engine", "use crate::store::Store;"),
    ]);
    assert_eq!(cycle_edges(&graph), ["engine -> store", "store -> engine"]);
}
