use super::*;

    use super::*;

    fn call(
        vocab: &[&str],
        fields: &[u32],
        field_off: &[u32],
        n_entries: usize,
        qids: &[i32],
        qtoks: &[&str],
    ) -> (Vec<f32>, Vec<u32>, Vec<u8>) {
        let mut blob: Vec<u8> = Vec::new();
        let mut voff: Vec<u32> = vec![0];
        for t in vocab {
            blob.extend_from_slice(t.as_bytes());
            voff.push(blob.len() as u32);
        }
        let mut qblob: Vec<u8> = Vec::new();
        let mut qoff: Vec<u32> = vec![0];
        for t in qtoks {
            qblob.extend_from_slice(t.as_bytes());
            qoff.push(qblob.len() as u32);
        }
        let mut scores = vec![0f32; n_entries];
        let mut hits = vec![0u32; n_entries];
        let mut fuzzy = vec![0u8; n_entries];
        let rc = unsafe {
            rb_catalogue_score(
                blob.as_ptr(),
                blob.len(),
                voff.as_ptr(),
                vocab.len(),
                fields.as_ptr(),
                fields.len(),
                field_off.as_ptr(),
                n_entries,
                qids.as_ptr(),
                qblob.as_ptr(),
                qblob.len(),
                qoff.as_ptr(),
                qtoks.len(),
                scores.as_mut_ptr(),
                hits.as_mut_ptr(),
                fuzzy.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        (scores, hits, fuzzy)
    }

    // vocab: weather forecast city stock price symbol
    // e0: name{weather} desc{forecast,city} params{} examples{}
    // e1: name{stock,price} desc{} params{symbol} examples{}
    fn fixture() -> (Vec<&'static str>, Vec<u32>, Vec<u32>) {
        let vocab = vec!["weather", "forecast", "city", "stock", "price", "symbol"];
        let fields = vec![0, 1, 2, 3, 4, 5];
        let off = vec![0, 1, 3, 3, 3, 5, 5, 6, 6];
        (vocab, fields, off)
    }

    #[test]
    fn catalogue_score_exact() {
        let (vocab, fields, off) = fixture();
        let (scores, hits, fuzzy) = call(&vocab, &fields, &off, 2, &[0, 2], &["weather", "city"]);
        // idf = ln(2); weights: name 1, desc sqrt(1.5), params sqrt(3)
        let idf = 2f32.ln();
        let want0 = idf + (1.5f32).sqrt() * idf;
        assert!((scores[0] - want0).abs() < 1e-4, "{} vs {}", scores[0], want0);
        assert_eq!(hits[0], 2);
        assert_eq!(fuzzy[0], 0);
        assert!(scores[1].abs() < 1e-6, "{}", scores[1]);
    }

    #[test]
    fn catalogue_score_fuzzy_name() {
        let (vocab, fields, off) = fixture();
        let (scores, hits, fuzzy) = call(&vocab, &fields, &off, 2, &[-1], &["wether"]);
        // dice(wether, weather) = 4/9; idf_default = ln(3); name weight 1
        let want0 = 0.5 * (4.0 / 9.0) * 3f32.ln();
        assert!((scores[0] - want0).abs() < 1e-4, "{} vs {}", scores[0], want0);
        assert_eq!(hits[0], 1);
        assert_eq!(fuzzy[0], 1);
        assert!(scores[1].abs() < 1e-6, "{}", scores[1]);
    }

    #[test]
    fn catalogue_caps_reject_oversize_entry_count() {
        // Caps are checked before any buffer is read.
        let blob = [0u8; 4];
        let off = [0u32; 2];
        let fields = [0u32; 1];
        let foff = [0u32; 2];
        let qids = [0i32; 1];
        let qblob = [0u8; 1];
        let qoff = [0u32; 2];
        let mut scores = [0f32; 1];
        let mut hits = [0u32; 1];
        let mut fuzzy = [0u8; 1];
        let rc = unsafe {
            rb_catalogue_score(
                blob.as_ptr(), blob.len(), off.as_ptr(), 1,
                fields.as_ptr(), fields.len(), foff.as_ptr(), 8193,
                qids.as_ptr(), qblob.as_ptr(), qblob.len(), qoff.as_ptr(), 1,
                scores.as_mut_ptr(), hits.as_mut_ptr(), fuzzy.as_mut_ptr(),
            )
        };
        assert_eq!(rc, -4);
    }

    #[test]
    fn catalogue_rejects_corrupt_offsets() {
        let blob = b"weather";
        let off = [0u32, 7, 3]; // non-monotonic
        let fields = [0u32; 1];
        let foff = [0u32, 1, 1, 1, 1];
        let qids = [0i32; 1];
        let qblob = b"weather";
        let qoff = [0u32, 7];
        let mut scores = [0f32; 1];
        let mut hits = [0u32; 1];
        let mut fuzzy = [0u8; 1];
        let rc = unsafe {
            rb_catalogue_score(
                blob.as_ptr(), blob.len(), off.as_ptr(), 2,
                fields.as_ptr(), fields.len(), foff.as_ptr(), 1,
                qids.as_ptr(), qblob.as_ptr(), qblob.len(), qoff.as_ptr(), 1,
                scores.as_mut_ptr(), hits.as_mut_ptr(), fuzzy.as_mut_ptr(),
            )
        };
        assert_eq!(rc, -4);
    }


