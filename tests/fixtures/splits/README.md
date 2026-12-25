# swissprot_215.fasta

215 reviewed (Swiss-Prot) sequences fetched once on 2026-12-25 from the UniProt REST stream endpoint
(`https://rest.uniprot.org/uniprotkb/stream`, `format=fasta`), three queries concatenated:

1. `(reviewed:true) AND (gene_exact:HBB) AND (taxonomy_id:40674)`  (152 mammalian haemoglobin beta chains)
2. `(reviewed:true) AND (gene_exact:CYCS) AND (taxonomy_id:7742)`   (29 vertebrate cytochrome c)
3. `(reviewed:true) AND (gene_exact:INS) AND (taxonomy_id:40674)`   (34 mammalian insulin precursors)

sha256 `cd6538f923e7974bf228e88041c58fff7b15ec9ef1d84af22a077dc4cf7af604`, 47,411 bytes. Three unrelated
families, so within-family pairs span about 40-100 % identity and between-family pairs have no hits.
The file is data only and is never executed.
