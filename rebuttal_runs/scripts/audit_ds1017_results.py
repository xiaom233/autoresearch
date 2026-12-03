#!/usr/bin/env python3
"""Audit committed DS-1017 records; standard library only, no GPU or mutation of source data."""
import argparse, collections, csv, hashlib, json, math, statistics
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--out',type=Path,default=Path('rebuttal_runs/DS1017_AUDIT'))
    args=ap.parse_args(); root=args.root.resolve()
    out=args.out if args.out.is_absolute() else root/args.out
    out.mkdir(parents=True,exist_ok=True)
    checks=[]; corrections=[]; inventory={}; tables={}; sources={}
    def check(name,ok,detail):
        checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail))
    def readcsv(name):
        return list(csv.DictReader((root/'benchmark_results'/name).open(encoding='utf-8-sig')))
    for group in ['E6A_R0','E6A_final','E6B_final','E6C_final']:
        ded={}; duplicates=[]
        files=sorted((root/'rebuttal_runs/ds1017_lpips'/group).glob('*.jsonl'))
        for file in files:
            sources[str(file.relative_to(root))]=hashlib.sha256(file.read_bytes()).hexdigest()
            for line in file.open(encoding='utf-8'):
                if not line.strip(): continue
                r=json.loads(line); key=(r['run_id'],r['dataset'],r['image_id'])
                if key in ded:
                    old=ded[key]
                    duplicates.append({'key':key,'same_checkpoint':old.get('checkpoint_sha256')==r.get('checkpoint_sha256'),
                                       'max_metric_difference':max(abs(old[m]-r[m]) for m in ['psnr_rgb','ssim_rgb','lpips_vgg'])})
                ded[key]=r
        rs=list(ded.values()); tables[group]=rs
        by=collections.defaultdict(list)
        for r in rs: by[(r['run_id'],r['scenario_id'],r['dataset'])].append(r)
        bad=[]
        for key,v in by.items():
            if len(v)!=(100 if key[2]=='DIV2K' else 250): bad.append((key,len(v)))
        check(group+' coverage',len(rs)==16800 and len(by)==96 and not bad,dict(rows=len(rs),run_dataset_cells=len(by),bad_cells=bad))
        finite=all(all(isinstance(r[m],(float,int)) and math.isfinite(r[m]) for m in ['psnr_rgb','ssim_rgb','lpips_vgg']) for r in rs)
        check(group+' finite metrics',finite,'PSNR/SSIM/LPIPS must be finite')
        check(group+' metric ranges',all(-1<=r['ssim_rgb']<=1 and r['lpips_vgg']>=0 for r in rs),'SSIM [-1,1]; LPIPS >=0')
        check(group+' duplicate checkpoints',all(x['same_checkpoint'] for x in duplicates),duplicates[:8])
        inventory[group]={'unique_rows':len(rs),'raw_duplicate_rows':len(duplicates),'files':len(files),'duplicate_max_delta':max((x['max_metric_difference'] for x in duplicates),default=0)}
        tag={'E6A_R0':'E6A_full24','E6A_final':'E6A_full24','E6B_final':'E6B_full24','E6C_final':'E6C_support_size'}[group]
        path=root/'rebuttal_runs'/tag/('selection.jsonl' if group=='E6A_R0' else 'selection_final.jsonl')
        selection={json.loads(l)['run_id']:json.loads(l) for l in path.open(encoding='utf-8') if l.strip()}
        mismatch=[]
        for r in rs:
            s=selection.get(r['run_id'])
            if not s or s.get('checkpoint_sha256')!=r.get('checkpoint_sha256'):
                mismatch.append((r['run_id'],r.get('checkpoint_sha256')))
        check(group+' selected checkpoint hashes',not mismatch,dict(mismatches=len(mismatch),examples=mismatch[:3]))
        for s in selection.values():
            if 'candidates' in s and s['candidates']:
                best=max(float(c['support_psnr']) for c in s['candidates'])
                check(group+' support selection '+s['run_id'],float(s['support_psnr'])>=best-1e-6,dict(selected=s['support_psnr'],best_candidate=best))
    # Same benchmark LQ images must match across all variants and reps.
    hashes=collections.defaultdict(set)
    for rs in tables.values():
        for r in rs: hashes[(r['scenario_id'],r['dataset'],r['image_id'])].add(r.get('lq_sha256'))
    badhash=[k for k,v in hashes.items() if len(v)!=1 or None in v]
    check('Shared test LQ hashes across all four groups',not badhash,dict(image_keys=len(hashes),mismatches=len(badhash),examples=badhash[:8]))
    # Reproduce every summary CSV metric from the LPIPS-pass per-image records.
    variants={'DS1017-R0':('E6A_R0',None),'DS1017-final':('E6A_final',None),
              'DS1017-setA':('E6B_final','setA'),'DS1017-setB':('E6B_final','setB'),
              'DS1017-size1':('E6C_final','size1'),'DS1017-size3':('E6C_final','size3'),'DS1017-size5':('E6B_final','setA')}
    summary=readcsv('ds1017_summary.csv'); scenario=readcsv('ds1017_scenarios.csv')
    reference=json.loads((root/'rebuttal_runs/E6A_full24/e6a_full24_summary.json').read_text(encoding='utf-8'))['final']['scenarios']
    gt={sid:int(row['gt_steps']) for sid,row in reference.items()}
    # Source exp41/degradation_gt is server-only. This local check uses the
    # committed GT copy, not an independent verification of original GT files.
    check('GT step stratification',collections.Counter(gt.values())=={1:8,2:8,3:8},dict(collections.Counter(gt.values())))
    for row in summary:
        group,filt=variants[row['variant']]
        rs=[r for r in tables[group] if r['dataset']==row['dataset'] and (filt is None or r.get('support_set')==filt)]
        by=collections.defaultdict(list)
        for r in rs: by[r['scenario_id']].append(r)
        for metric,field in [('psnr','psnr_rgb'),('ssim','ssim_rgb'),('lpips','lpips_vgg')]:
            for n in [None,1,2,3]:
                vals=[statistics.mean(r[field] for r in v) for sid,v in by.items() if n is None or gt[sid]==n]
                actual=statistics.mean(vals); col=f'overall_{metric}' if n is None else f'deg{n}_{metric}'
                check(f"CSV {row['variant']} {row['dataset']} {col}",abs(actual-float(row[col]))<0.000051,dict(actual=actual,reported=float(row[col])))
    # Recompute rep-specific and repeatability statistics from ONE evaluation pass.
    current=[]
    for group in ['E6A_R0','E6A_final','E6B_final','E6C_final']:
        rs=tables[group]
        for ds in ['DIV2K','LSDIR']:
            per=collections.defaultdict(list)
            for r in rs:
                if r['dataset']==ds: per[(r['scenario_id'],r['run_id'])].append(r['psnr_rgb'])
            by=collections.defaultdict(list)
            for (sid,run),v in per.items(): by[sid].append(statistics.mean(v))
            means=[statistics.mean(v) for v in by.values()]
            record={'group':group,'dataset':ds,'mean_psnr':statistics.mean(means),
                    'mean_within_scenario_SD':statistics.mean(statistics.stdev(v) for v in by.values()),
                    'max_gap':max(max(v)-min(v) for v in by.values())}
            current.append(record)
    roundcsv=readcsv('ds1017_rounds.csv')
    for row in roundcsv:
        if '-rep' not in row['configuration']: continue
        group='E6A_R0' if '-R0-' in row['configuration'] else 'E6A_final'
        rep=row['configuration'].split('-')[-1]
        for ds in ['DIV2K','LSDIR']:
            rs=[r for r in tables[group] if r['run_id'].endswith('_'+rep) and r['dataset']==ds]
            for metric,field in [('PSNR','psnr_rgb'),('SSIM','ssim_rgb'),('LPIPS','lpips_vgg')]:
                by=collections.defaultdict(list)
                for r in rs: by[r['scenario_id']].append(r[field])
                actual=statistics.mean(statistics.mean(v) for v in by.values())
                check(f"Single rep {row['configuration']} {ds} {metric}",abs(actual-float(row[ds+'_'+metric]))<0.000051,dict(actual=actual,reported=float(row[ds+'_'+metric])))
    # Verify each detailed DC score against the strings of its GT/predicted chain.
    def parse(s):
        import re
        return re.findall(r'([^| ()]+)\((\d+)\)',s)
    mismatch=[]
    for r in readcsv('blind_id_detail_ds1017.csv'):
        g=parse(r['gt_pipeline']); p=parse(r['pred_pipeline'])
        t=sum(i<len(p) and a[0]==p[i][0] for i,a in enumerate(g))
        sp=sum(i<len(p) and a==p[i] for i,a in enumerate(g))
        if len(g)!=int(r['gt_steps']) or t!=int(r['type_match']) or sp!=int(r['spec_match']): mismatch.append(r)
    check('DC detail position matches',not mismatch,dict(mismatches=len(mismatch)))
    result={'scope':'Record-level audit only; no pixel-level GPU recomputation, training reruns, checkpoint binary hashes or model-backend attribution are independently verified locally.',
            'checks':checks,'inventory':inventory,'same_pass_variability':current,'source_sha256':sources}
    (out/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    failed=[c for c in checks if c['status']=='FAIL']
    md='# DS-1017 实验结果审计\n\n'+f'{len(checks)} checks; {len(failed)} failed.\n\n'
    md+='核验逐图覆盖、指标有限性、同图LQ哈希、选中checkpoint哈希字段、汇总与盲识别计数；不等于本地重算图像指标或重新训练。\n\n'
    md+='## 必须核查/修正\n\n'
    for c in failed: md+='- **'+c['check']+'**: `'+json.dumps(c['detail'],ensure_ascii=False)+'`\n'
    if not failed: md+='- 无记录级不一致。\n'
    md+='\n## 同一复评pass的PSNR统计\n\n|Group|Dataset|Mean|Mean within-SD|Max gap|\n|---|---|---:|---:|---:|\n'
    for r in current: md+='|'+r['group']+'|'+r['dataset']+'|'+f"{r['mean_psnr']:.6f}|{r['mean_within_scenario_SD']:.6f}|{r['max_gap']:.6f}|\n"
    md+='\n完整逐项证据与源文件哈希见 audit.json。旧fixed_lq_sensitivity与新LPIPS复评pass有GPU数值差异，最终投稿应统一来源，不跨pass拼接统计。\n'
    (out/'audit.md').write_text(md,encoding='utf-8')
    print(json.dumps({'checks':len(checks),'failures':len(failed),'out':str(out),'variability':current},ensure_ascii=True,indent=2))
    return 1 if failed else 0

if __name__=='__main__':
    raise SystemExit(main())
