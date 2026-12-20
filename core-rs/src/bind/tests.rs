use super::*;


    fn spec(props: Value, required: &[&str]) -> Value {
        json!({"name": "t", "parameters": {"type": "object", "properties": props, "required": required}})
    }

    fn bind(spec_v: &Value, text: &str, prevs: &[&str], allow_def: bool) -> Value {
        let spec_bytes = serde_json::to_vec(spec_v).unwrap();
        let mut prev_blob: Vec<u8> = Vec::new();
        let mut prev_off: Vec<u32> = vec![0];
        for p in prevs {
            prev_blob.extend_from_slice(p.as_bytes());
            prev_off.push(prev_blob.len() as u32);
        }
        let mut out_buf: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let today = b"2026-12-13";
        let rc = unsafe {
            rb_bind_arguments(
                spec_bytes.as_ptr(), spec_bytes.len(),
                text.as_ptr(), text.len(),
                prev_blob.as_ptr(), prev_blob.len(), prev_off.as_ptr(), prevs.len(),
                if allow_def { 1 } else { 0 },
                today.as_ptr(), today.len(),
                &mut out_buf, &mut out_len,
            )
        };
        assert_eq!(rc, 0);
        let bytes = unsafe { std::slice::from_raw_parts(out_buf, out_len) }.to_vec();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        v
    }

    fn arg<'a>(ir: &'a Value, k: &str) -> &'a Value {
        &ir["arguments"][k]
    }

    #[test]
    fn binds_typed_scalars_with_provenance() {
        let s = spec(json!({"city": {"type": "string"}, "count": {"type": "integer"}}), &["city", "count"]);
        let ir = bind(&s, "weather in Berlin for 3 days", &[], false);
        assert_eq!(arg(&ir, "city")["value"], json!("Berlin"));
        assert_eq!(arg(&ir, "city")["source"], json!("user_text"));
        assert_eq!(arg(&ir, "count")["value"], json!(3));
        assert_eq!(ir["schema_valid"], json!(true));
    }

    #[test]
    fn refs_and_combinators() {
        let s = json!({"name": "t", "$defs": {"n": {"type": "integer", "minimum": 1}},
                       "parameters": {"type": "object", "properties": {
                           "n": {"$ref": "#/$defs/n"},
                           "kind": {"oneOf": [{"type": "string", "enum": ["a"]}, {"type": "string", "enum": ["b"]}]}
                       }, "required": ["n"]}});
        let ir = bind(&s, "n is 5 and kind is a", &[], false);
        assert_eq!(arg(&ir, "n")["value"], json!(5));
        assert_eq!(arg(&ir, "kind")["value"], json!("a"));
        assert_eq!(ir["schema_valid"], json!(true));
    }

    #[test]
    fn oneof_ambiguous_refuses() {
        let s = spec(json!({"x": {"oneOf": [{"type": "string"}, {"type": "string", "minLength": 1}]}}), &["x"]);
        let ir = bind(&s, "x is hello", &[], false);
        assert!(ir["missing_required"].as_array().unwrap().iter().any(|m| m == "x"), "{}", ir);
    }

    #[test]
    fn nested_and_array() {
        let s = spec(json!({
            "addr": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            "tags": {"type": "array", "items": {"type": "string"}}
        }), &["addr"]);
        let ir = bind(&s, "city Berlin, tags alpha, beta", &[], false);
        assert_eq!(arg(&ir, "addr")["value"]["city"], json!("Berlin"));
        assert_eq!(arg(&ir, "tags")["value"], json!(["alpha", "beta"]));
    }

    #[test]
    fn range_validation_and_multi_number() {
        let s = spec(json!({
            "lo": {"type": "integer", "description": "minimum value"},
            "hi": {"type": "integer", "description": "maximum value"}
        }), &[]);
        let ir = bind(&s, "between 2 and 9", &[], false);
        assert_eq!(arg(&ir, "lo")["value"], json!(2));
        assert_eq!(arg(&ir, "hi")["value"], json!(9));
        let s2 = spec(json!({"n": {"type": "integer", "minimum": 10}}), &["n"]);
        let ir2 = bind(&s2, "n is 3", &[], false);
        assert_eq!(ir2["schema_valid"], json!(false));
        assert!(ir2["invalid"].as_array().unwrap().iter().any(|m| m == "n"), "{}", ir2);
    }

    #[test]
    fn previous_result_source_and_default_gate() {
        let s = spec(json!({"code": {"type": "string"}}), &["code"]);
        let ir = bind(&s, "what is the code", &["result code: ZX42"], false);
        assert_eq!(arg(&ir, "code")["value"], json!("ZX42"));
        assert_eq!(arg(&ir, "code")["source"], json!("previous_result"));
        let s2 = spec(json!({"x": {"type": "string", "default": "fallback"}}), &["x"]);
        let ir2 = bind(&s2, "nothing here", &[], false);
        assert!(ir2["missing_required"].as_array().unwrap().iter().any(|m| m == "x"), "{}", ir2);
        let ir3 = bind(&s2, "nothing here", &[], true);
        assert_eq!(arg(&ir3, "x")["value"], json!("fallback"));
        assert_eq!(arg(&ir3, "x")["source"], json!("approved_default"));
    }

    #[test]
    fn ffi_caps_reject_oversize_before_reading() {
        let spec = b"{}";
        let text = b"hi";
        let today = b"2026-12-13";
        let mut out_buf: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let rc = unsafe {
            rb_bind_arguments(
                spec.as_ptr(), spec.len(),
                text.as_ptr(), 300_000,
                std::ptr::null(), 0, std::ptr::null(), 0,
                0,
                today.as_ptr(), today.len(),
                &mut out_buf, &mut out_len,
            )
        };
        assert_eq!(rc, -4);
    }

    #[test]
    fn unicode_text_binds_without_panic() {
        let s = spec(json!({"city": {"type": "string"}}), &["city"]);
        let ir = bind(&s, "café in Berlin for 3 days", &[], false);
        assert_eq!(arg(&ir, "city")["value"], json!("Berlin"));
    }

    #[test]
    fn ref_cycle_terminates() {
        let s = json!({"name": "t",
                       "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}},
                       "parameters": {"type": "object", "properties": {
                           "x": {"$ref": "#/$defs/a"}}, "required": ["x"]}});
        let ir = bind(&s, "x is 1", &[], false);
        // Terminates with a refusal (missing/invalid), never hangs.
        assert_eq!(ir["schema_valid"], json!(false));
    }

    #[test]
    fn dates_match_ctl_semantics() {
        // 2026-12-13 is a Sunday.
        assert_eq!(weekday_mon0(2026, 12, 13), 6);
        let s = spec(json!({"d": {"type": "string", "description": "due date"}}), &["d"]);
        let ir = bind(&s, "due friday", &[], false);
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-11")); // this week's Friday (ctl week semantics)
        let ir = bind(&s, "due next friday", &[], false);
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-18"));
        let ir = bind(&s, "due next sunday", &[], false);
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-20"));
        let ir = bind(&s, "due 25/12/2026", &[], false);
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-25"));
    }

    #[test]
    fn anyof_first_match_and_validation() {
        let s = spec(json!({"x": {"anyOf": [
            {"type": "string", "enum": ["a"]},
            {"type": "integer", "minimum": 5}]}}), &["x"]);
        let ir = bind(&s, "x is a", &[], false);
        assert_eq!(arg(&ir, "x")["value"], json!("a"));
        assert_eq!(ir["schema_valid"], json!(true));
        // Binds the integer branch, but validation rejects it (minimum).
        let ir = bind(&s, "x is 3", &[], false);
        assert_eq!(arg(&ir, "x")["value"], json!(3));
        assert_eq!(ir["schema_valid"], json!(false));
        assert!(ir["invalid"].as_array().unwrap().iter().any(|m| m == "x"), "{}", ir);
    }

    #[test]
    fn allof_merges_properties_and_required() {
        let s = json!({"name": "t",
                       "$defs": {"base": {"type": "object",
                                          "properties": {"x": {"type": "string"}},
                                          "required": ["x"]}},
                       "parameters": {"type": "object", "properties": {
                           "cfg": {"allOf": [
                               {"$ref": "#/$defs/base"},
                               {"type": "object",
                                "properties": {"y": {"type": "integer"}},
                                "required": ["y"]}]}},
                                      "required": ["cfg"]}});
        let ir = bind(&s, "x: hello, y: 4", &[], false);
        assert_eq!(arg(&ir, "cfg")["value"]["x"], json!("hello"));
        assert_eq!(arg(&ir, "cfg")["value"]["y"], json!(4));
        assert_eq!(ir["schema_valid"], json!(true));
    }

    #[test]
    fn array_of_objects_clause_wise() {
        let s = spec(json!({"items": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "qty": {"type": "integer"}},
            "required": ["name"]}}}), &[]);
        let ir = bind(&s, "items \"apples\" qty 2; \"pears\" qty 3", &[], false);
        let items = arg(&ir, "items")["value"].as_array().expect("array");
        assert_eq!(items.len(), 2, "{}", ir);
        assert_eq!(items[0]["name"], json!("apples"));
        assert_eq!(items[0]["qty"], json!(2));
        assert_eq!(items[1]["name"], json!("pears"));
        assert_eq!(items[1]["qty"], json!(3));
    }

    #[test]
    fn array_scalar_items_collect_every_candidate() {
        // "and" inside one clause is two items, not one.
        let s = spec(json!({"stops": {"type": "array",
                                      "items": {"type": "string"}}}), &[]);
        let ir = bind(&s, "drive with stops at Santa Barbara and Monterey", &[], false);
        let vals: Vec<String> = arg(&ir, "stops")["value"].as_array().unwrap()
            .iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        assert!(vals.iter().any(|v| v.contains("Santa Barbara")), "{:?}", vals);
        assert!(vals.iter().any(|v| v.contains("Monterey")), "{:?}", vals);
        // quoted spans are the items when present.
        let s2 = spec(json!({"predictors": {"type": "array",
                                            "items": {"type": "string"}}}), &[]);
        let ir2 = bind(&s2, "model with predictors 'Age', 'Income' and 'Education'", &[], false);
        assert_eq!(arg(&ir2, "predictors")["value"],
                   json!(["Age", "Income", "Education"]), "{}", ir2);
        // numeric items take every number in the region, in order.
        let s3 = spec(json!({"nums": {"type": "array",
                                      "items": {"type": "integer"}}}), &[]);
        let ir3 = bind(&s3, "average of [12, 15, 18]", &[], false);
        assert_eq!(arg(&ir3, "nums")["value"], json!([12, 15, 18]), "{}", ir3);
        // enum items match declared values only.
        let s4 = spec(json!({"diet": {"type": "array",
                                      "items": {"type": "string",
                                                "enum": ["vegan", "kosher"]}}}), &[]);
        let ir4 = bind(&s4, "a restaurant with a vegan menu, kosher too", &[], false);
        assert_eq!(arg(&ir4, "diet")["value"], json!(["vegan", "kosher"]), "{}", ir4);
    }

    #[test]
    fn bfcl_container_type_names_bind() {
        // `float` is a number in the dataset's vocabulary.
        let s = spec(json!({"interval": {"type": "array",
                                         "items": {"type": "float"}}}), &[]);
        let ir = bind(&s, "integrate over the interval [0, 2.5, 10]", &[], false);
        assert_eq!(arg(&ir, "interval")["value"], json!([0.0, 2.5, 10.0]), "{}", ir);
        // `dict` is an object; its declared properties bind, and validation
        // must accept the object under the non-standard type name.
        let s2 = spec(json!({"conditions": {"type": "dict",
                                            "properties": {"department": {"type": "string"},
                                                           "school": {"type": "string"}}}}), &[]);
        let ir2 = bind(&s2, "department is computer science and school is Berkeley",
                       &[], false);
        assert_eq!(arg(&ir2, "conditions")["value"]["department"],
                   json!("computer science"), "{}", ir2);
        assert_eq!(ir2["schema_valid"], json!(true), "{}", ir2);
        // `any` accepts whatever was bound and never invalidates the call.
        let s3 = spec(json!({"data": {"type": "any"}}), &["data"]);
        let ir3 = bind(&s3, "train the model on data from the survey", &[], false);
        assert!(ir3["invalid"].as_array().unwrap().is_empty(), "{}", ir3);
        // tuple positional form: items is a list of schemas.
        let s4 = spec(json!({"point": {"type": "tuple",
                                       "items": [{"type": "float"},
                                                 {"type": "float"}]}}), &[]);
        let ir4 = bind(&s4, "the point (37.7749, -122.4194)", &[], false);
        assert_eq!(arg(&ir4, "point")["value"], json!([37.7749, -122.4194]), "{}", ir4);
    }

    #[test]
    fn dict_named_pairs() {
        let s = spec(json!({"info": {"type": "dict",
            "properties": {"name": {"type": "string"},
                           "email": {"type": "string"}}}}), &[]);
        let text = "Update my information with 'name':'John Doe', 'email':'johndoe@email.com' in the database";
        let ir = bind(&s, text, &[], false);
        println!("{}", ir);
        assert_eq!(arg(&ir, "info")["value"]["name"], json!("John Doe"));
        assert_eq!(arg(&ir, "info")["value"]["email"], json!("johndoe@email.com"));
    }

    #[test]
    fn tuple_group_reads_one_parenthesized_argument() {
        let s = spec(json!({"coord1": {"type": "tuple", "items": {"type": "float"}},
                            "coord2": {"type": "tuple", "items": {"type": "float"}}}), &[]);
        let ir = bind(&s, "distance between (33.4484 N, 112.0740 W) and (34.0522 N, 118.2437 W)",
                      &[], false);
        assert_eq!(arg(&ir, "coord1")["value"], json!([33.4484, -112.074]), "{}", ir);
        assert_eq!(arg(&ir, "coord2")["value"], json!([34.0522, -118.2437]), "{}", ir);
    }

    #[test]
    fn pattern_failure_binds_but_invalidates() {
        let s = spec(json!({"code": {"type": "string",
                                     "pattern": "^[A-Z]{2}[0-9]{2}$"}}), &["code"]);
        let ir = bind(&s, "code xyz", &[], false);
        assert_eq!(arg(&ir, "code")["value"], json!("xyz"));
        assert_eq!(ir["schema_valid"], json!(false));
        assert!(ir["invalid"].as_array().unwrap().iter().any(|m| m == "code"), "{}", ir);
    }

    #[test]
    fn additional_properties_violation() {
        let schema = json!({"type": "object",
                            "properties": {"a": {"type": "integer"}},
                            "additionalProperties": false});
        let mut out = Vec::new();
        validate(&json!({"a": 1, "b": 2}), &schema, &schema, "", &mut out, 0);
        assert!(out.iter().any(|v| v.contains("additional property")), "{:?}", out);
    }

    #[test]
    fn bool_money_time_and_slipped_weekday() {
        let s = spec(json!({
            "ok": {"type": "boolean"},
            "amount": {"type": "number", "description": "amount"},
            "at": {"type": "string", "description": "time of the reminder"},
            "d": {"type": "string", "description": "due date"}}), &[]);
        let ir = bind(&s, "ok yes amount $42 at 3pm due frday", &[], false);
        assert_eq!(arg(&ir, "ok")["value"], json!(true), "{}", ir);
        assert_eq!(arg(&ir, "amount")["value"], json!(42.0));
        assert_eq!(arg(&ir, "at")["value"], json!("15:00"));
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-11"));
    }

    #[test]
    fn number_from_previous_result() {
        let s = spec(json!({"n": {"type": "integer"}}), &["n"]);
        let ir = bind(&s, "what is n", &["result n is 7"], false);
        assert_eq!(arg(&ir, "n")["value"], json!(7));
        assert_eq!(arg(&ir, "n")["source"], json!("previous_result"));
    }

    #[test]
    fn required_title_not_stolen_by_optional_body() {
        let s = spec(json!({
            "title": {"type": "string", "description": "issue title"},
            "body": {"type": "string", "description": "issue body"},
            "assignee": {"type": "string", "description": "who owns it"}}), &["title"]);
        let ir = bind(&s, "open an issue titled login bug, assign to sam", &[], false);
        assert_eq!(arg(&ir, "title")["value"], json!("login bug"), "{}", ir);
        assert_eq!(arg(&ir, "assignee")["value"], json!("sam"));
        assert!(arg(&ir, "body").is_null(), "{}", ir);
    }

    #[test]
    fn clause_split_survives_multibyte_text() {
        // En-dash (3-byte UTF-8) before the separator: byte-wise
        // iteration must not slice inside the character.
        let s = spec(json!({"tags": {"type": "array",
                                     "items": {"type": "string"}}}), &[]);
        let ir = bind(&s, "tags alpha – beta, gamma", &[], false);
        let vals = arg(&ir, "tags")["value"].as_array().expect("array");
        let texts: Vec<String> = vals.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        assert!(texts.iter().any(|t| t.contains("alpha")), "{:?}", texts);
        assert!(texts.iter().any(|t| t.contains("gamma")), "{:?}", texts);
    }

    #[test]
    fn empty_schema_is_valid() {
        let s = spec(json!({}), &[]);
        let ir = bind(&s, "anything at all", &[], false);
        assert_eq!(ir["schema_valid"], json!(true));
        assert_eq!(ir["arguments"].as_object().unwrap().len(), 0);
    }

    #[test]
    fn pattern_argument_takes_the_glob_not_the_directory() {
        let s = spec(json!({
            "path": {"type": "string",
                     "description": "Starting directory for the search"},
            "pattern": {"type": "string",
                        "description": "Glob pattern for the files to match"}}),
            &["path", "pattern"]);
        let ir = bind(&s, "search for *.py files in /tmp", &[], false);
        assert_eq!(arg(&ir, "path")["value"], json!("/tmp"), "{}", ir);
        assert_eq!(arg(&ir, "pattern")["value"], json!("*.py"), "{}", ir);
    }

#[test]
fn array_bracket_literals_and_range_frames() {
    // a range frame states a numeric array's endpoints
    let s = spec(json!({"pair": {"type": "array", "items": {"type": "number"},
                                 "maxItems": 2}}), &[]);
    let ir = bind(&s, "interval from x=1 to x=3", &[], false);
    assert_eq!(arg(&ir, "pair")["value"], json!([1.0, 3.0]), "{}", ir);
    // an explicit bracketed literal wins over a range frame
    let s2 = spec(json!({"nums": {"type": "array", "items": {"type": "number"}}}), &[]);
    let ir2 = bind(&s2, "average of [12, 15, 18] between 0 and 100", &[], false);
    assert_eq!(arg(&ir2, "nums")["value"], json!([12.0, 15.0, 18.0]), "{}", ir2);
    // two array properties take one bracketed group each, in declaration order
    let s3 = spec(json!({"a": {"type": "array", "items": {"type": "integer"}},
                         "b": {"type": "array", "items": {"type": "integer"}}}), &[]);
    let ir3 = bind(&s3, "Control [10, 15, 12] and Treated [18, 16, 17]", &[], false);
    assert_eq!(arg(&ir3, "a")["value"], json!([10, 15, 12]), "{}", ir3);
    assert_eq!(arg(&ir3, "b")["value"], json!([18, 16, 17]), "{}", ir3);
    // a scalar does not take a figure out of a bracketed list
    let s4 = spec(json!({"data": {"type": "array", "items": {"type": "integer"}},
                          "alpha": {"type": "number"}}), &[]);
    let ir4 = bind(&s4, "data [10, 15] with alpha equals to 0.05", &[], false);
    assert_eq!(arg(&ir4, "alpha")["value"], json!(0.05), "{}", ir4);
}

#[test]
fn bracket_literals_keep_their_nesting() {
    // a flat literal
    let s = spec(json!({"nums": {"type": "array", "items": {"type": "number"}}}), &[]);
    let ir = bind(&s, "average of [12, 15, 18] between 0 and 100", &[], false);
    assert_eq!(arg(&ir, "nums")["value"], json!([12.0, 15.0, 18.0]), "{}", ir);
    // a nested literal: the matrix is two rows, not four scalars
    let s2 = spec(json!({"matrix": {"type": "array",
                                    "items": {"type": "array",
                                              "items": {"type": "number"}}}}), &[]);
    let ir2 = bind(&s2, "the table [ [10, 20], [30, 40] ]", &[], false);
    assert_eq!(arg(&ir2, "matrix")["value"],
               json!([[10.0, 20.0], [30.0, 40.0]]), "{}", ir2);
    // a literal that does not fit the schema falls through, not in
    let s3 = spec(json!({"pair": {"type": "array", "items": {"type": "number"},
                                  "maxItems": 2}}), &[]);
    let ir3 = bind(&s3, "the pair [1, 2, 3, 4]", &[], false);
    // the over-long literal is not accepted as a valid argument
    assert!(ir3["invalid"].as_array().unwrap().iter()
            .any(|x| x == "pair"), "{}", ir3);
}

#[test]
fn array_regions_and_paren_literals() {
    // one argument never collects a sibling's values
    let s = spec(json!({"group1": {"type": "array", "items": {"type": "number"}},
                        "group2": {"type": "array", "items": {"type": "number"}}}), &[]);
    let ir = bind(&s, "group1 with the values 12, 24, 36 and group2 with the values 15, 30, 45", &[], false);
    assert_eq!(arg(&ir, "group1")["value"], json!([12.0, 24.0, 36.0]), "{}", ir);
    assert_eq!(arg(&ir, "group2")["value"], json!([15.0, 30.0, 45.0]), "{}", ir);
    // a parenthesized coordinate group is one literal point
    let s2 = spec(json!({"p1": {"type": "array", "items": {"type": "number"},
                                "maxItems": 2},
                         "p2": {"type": "array", "items": {"type": "number"},
                                "maxItems": 2}}), &[]);
    let ir2 = bind(&s2, "points (40.7128, -74.0060) and (34.0522, -118.2437)", &[], false);
    assert_eq!(arg(&ir2, "p1")["value"], json!([40.7128, -74.006]), "{}", ir2);
    assert_eq!(arg(&ir2, "p2")["value"], json!([34.0522, -118.2437]), "{}", ir2);
    // enum items match by stem, and a compound by all of its tokens
    let s3 = spec(json!({"traits": {"type": "array",
                                    "items": {"type": "string",
                                              "enum": ["strengths", "weaknesses"]}}}), &[]);
    let ir3 = bind(&s3, "strength and weakness traits", &[], false);
    assert_eq!(arg(&ir3, "traits")["value"], json!(["strengths", "weaknesses"]), "{}", ir3);
}

    #[test]
    fn multibyte_enum_value_does_not_panic() {
        // A declared enum value is external schema input and may be any
        // Unicode; the five-byte stem prefix must be taken on a char
        // boundary, not in the middle of a multibyte sequence.
        let s = spec(json!({"flavors": {"type": "array",
                                        "items": {"type": "string",
                                                  "enum": ["日本語テスト"]}}}), &[]);
        let ir = bind(&s, "the flavors are sweet", &[], false);
        assert!(ir.get("arguments").is_some(), "{}", ir);
    }

    #[test]
    fn multibyte_string_with_datetime_format_does_not_panic() {
        // format validation reads a fixed ten-byte date prefix; a value
        // with a multibyte character straddling byte 10 must be judged
        // invalid, not panic on a non-char-boundary slice.
        assert!(!schema::format_ok("日本語日本語日本語", "date-time"));
        assert!(schema::format_ok("2026-12-19T10:00:00", "date-time"));
    }

    #[test]
    fn array_regions_split_siblings_sharing_a_stem() {
        // dataset_A and dataset_B both stem to "dataset": the region must
        // be decided by the distinguishing token, and a clause naming the
        // sibling ends the region even when it repeats the shared stem.
        let s = spec(json!({
            "dataset_A": {"type": "array", "items": {"type": "integer"}},
            "dataset_B": {"type": "array", "items": {"type": "integer"}},
            "alpha": {"type": "number"}
        }), &["dataset_A", "dataset_B"]);
        let ir = bind(&s, "significance between dataset_A with the values 12, 24, 36 and dataset_B with the values 15, 30, 45", &[], false);
        assert_eq!(arg(&ir, "dataset_A")["value"], json!([12, 24, 36]), "{}", ir);
        assert_eq!(arg(&ir, "dataset_B")["value"], json!([15, 30, 45]), "{}", ir);
    }

    #[test]
    fn single_letter_enum_matches_symbols_not_articles() {
        let s = spec(json!({"preferences": {"type": "array",
            "items": {"type": "string", "enum": ["A", "T", "C", "G"]}}}), &[]);
        let ir = bind(&s, "generate a sequence including more G (Guanine) and C (Cytosine)",
                      &[], false);
        assert_eq!(arg(&ir, "preferences")["value"], json!(["G", "C"]), "{}", ir);
    }

    #[test]
    fn range_frame_keeps_negative_endpoint() {
        let s = spec(json!({"limits": {"type": "array",
                                       "items": {"type": "float"},
                                       "maxItems": 2}}), &[]);
        let ir = bind(&s, "between x = -1 and x = 2", &[], false);
        assert_eq!(arg(&ir, "limits")["value"], json!([-1.0, 2.0]), "{}", ir);
    }

    #[test]
    fn fraction_array_reads_percent_as_fraction() {
        let s = spec(json!({"contributions": {
            "type": "array", "items": {"type": "float"},
            "description": "percentage contributions which must sum to 1"}}),
            &[]);
        let ir = bind(&s, "trait A contributing 40% and trait B 60%", &[], false);
        assert_eq!(arg(&ir, "contributions")["value"], json!([0.4, 0.6]),
                   "{}", ir);
    }

    #[test]
    fn array_description_values_are_declared_items() {
        // A property with no enum still declares its values in prose.
        let s = spec(json!({"indexes": {
            "type": "array", "items": {"type": "string"},
            "description": "Supported indexes are 'S&P 500', 'Dow Jones', 'NASDAQ'."}}),
            &[]);
        let ir = bind(&s, "market performance of the S&P 500 and the Dow Jones over 5 days",
                      &[], false);
        assert_eq!(arg(&ir, "indexes")["value"],
                   json!(["S&P 500", "Dow Jones"]), "{}", ir);
    }

    #[test]
    fn string_items_drop_counts_and_prepositional_tails() {
        assert_eq!(strip_item_prefix("three bottles of olive oil"), "olive oil");
        assert_eq!(strip_item_prefix("a five pound bag of rice"), "rice");
        assert_eq!(strip_item_prefix("12 pack of bottled water"), "bottled water");
        assert_eq!(strip_item_prefix("A"), "A");
        assert_eq!(strip_item_prefix("10"), "10");
        assert_eq!(cut_item_tail("lettuce at the Whole Foods in Los Angeles", "items"),
                   "lettuce");
        assert_eq!(cut_item_tail("stops at Santa Barbara", "stops"),
                   "stops at Santa Barbara");
        assert_eq!(cut_item_tail("G for 4 measures", "progression"), "G");
    }

    #[test]
    fn ecosystem_type_spellings_bind() {
        // Java/JavaScript function docs capitalize their types and name
        // collection classes instead of JSON Schema's words.
        let s = spec(json!({
            "count": {"type": "Integer"},
            "on": {"type": "Boolean"},
            "label": {"type": "String"},
            "ids": {"type": "ArrayList", "items": {"type": "Long"}}
        }), &["count", "on", "label", "ids"]);
        let ir = bind(&s, "set count 7, on true, label alpha, ids [3, 4]", &[], false);
        assert_eq!(arg(&ir, "count")["value"], json!(7), "{}", ir);
        assert_eq!(arg(&ir, "on")["value"], json!(true), "{}", ir);
        assert_eq!(arg(&ir, "label")["value"], json!("alpha"), "{}", ir);
        assert_eq!(arg(&ir, "ids")["value"], json!([3, 4]), "{}", ir);
        assert_eq!(ir["schema_valid"], json!(true));
    }

    #[test]
    fn trail_cut_takes_the_earliest_boundary() {
        // "to" is tested before "and" but appears later: the value ends at
        // the first boundary in the text, not the first word in the list.
        assert_eq!(trail_cut("mapController and a composite UI element"),
                   "mapController");
        assert_eq!(trail_cut("Paris for 3 days"), "Paris");
    }

    #[test]
    fn coordinated_list_is_split_into_items() {
        let s = spec(json!({"stops": {"type": "array",
                                      "items": {"type": "string"}}}), &["stops"]);
        let ir = bind(&s, "Find the travel time by car from San Francisco to \
                           Los Angeles with stops at Santa Barbara and Monterey.",
                      &[], false);
        assert_eq!(arg(&ir, "stops")["value"],
                   json!(["Santa Barbara", "Monterey"]), "{}", ir);
    }

    #[test]
    fn head_noun_decides_proximity() {
        let s = spec(json!({"special_instructions": {"type": "string"}}), &[]);
        let ir = bind(&s, "make it served 'boiling hot' as the special request",
                      &[], false);
        assert_eq!(arg(&ir, "special_instructions")["value"],
                   json!("boiling hot"), "{}", ir);
    }

    #[test]
    fn assignment_names_the_value_and_the_variable() {
        let s = spec(json!({"value": {"type": "integer"},
                            "function_variable": {"type": "string"}}),
                     &["value", "function_variable"]);
        let ir = bind(&s, "Calculate the derivative of 2x^2 at x = 1", &[], false);
        assert_eq!(arg(&ir, "value")["value"], json!(1), "{}", ir);
        assert_eq!(arg(&ir, "function_variable")["value"], json!("x"), "{}", ir);
    }

    #[test]
    fn boolean_concepts_read_english_predicates() {
        let s = spec(json!({"keepState": {"type": "boolean"}}), &["keepState"]);
        let ir = bind(&s, "ensure the current state is preserved", &[], false);
        assert_eq!(arg(&ir, "keepState")["value"], json!(true), "{}", ir);
        let ir2 = bind(&s, "discard the current state", &[], false);
        assert_eq!(arg(&ir2, "keepState")["value"], json!(false), "{}", ir2);
    }

    #[test]
    fn suffix_style_name_reads_the_words_before_the_head() {
        let s = spec(json!({"base_branch": {"type": "string"}}), &["base_branch"]);
        let ir = bind(&s, "create the workspace on the master branch", &[], false);
        assert_eq!(arg(&ir, "base_branch")["value"], json!("master"), "{}", ir);

    }

    #[test]
    fn span_end_never_splits_a_multibyte_char() {
        // 68 ASCII bytes then a three-byte '’': the 70-byte span cap lands
        // inside the character unless the boundary backoff trims it.
        let text = format!("{}’ tail", "a".repeat(68));
        let end = super::span::span_end(&text, 0);
        assert!(text.is_char_boundary(end), "end {end} splits the char");
        assert!(end <= 70);
        assert_eq!(end, 68);
    }
