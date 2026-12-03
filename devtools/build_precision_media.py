#!/usr/bin/env python3
"""Render fixed primary windows from the verified copper precision raw subset."""

import argparse
import io
import json
from pathlib import Path

from benchmarks.publish_copper_precision import read
from benchmarks.research_followup import digest,write_json

ROOT=Path(__file__).resolve().parents[1]


def sources(main,native):
    records=[]
    for folder,kind in ((main,'main'),(native,'native')):
        proof=read(folder/'publication-verification.json'); evidence=read(folder/'evidence.json')
        if not proof['passed'] or proof['evidence_sha256']!=digest(folder/'evidence.json'):
            raise ValueError('Verified complete publication required')
        for name,sha in evidence['artifacts'].items():
            if digest(folder/name)!=sha: raise ValueError('Published input changed: '+name)
        for ident in evidence['full_raw_cases']:
            raw=folder/'selected-raw'/ident; receipt=read(raw/'complete.json'); case=receipt['case']
            if case['replica']!=0 or case['particles']!=864: raise ValueError('Fixed replica-zero raw subset required')
            path=raw/'configurations.npz'
            if digest(path)!=receipt['sha256']['configurations.npz']: raise ValueError('Recorded coordinates changed')
            records.append(dict(name=('main-'+case['state']) if kind=='main' else ('warm-'+case['engine']),
                source=path.relative_to(folder).as_posix(),archive=kind,
                coordinates_sha256=digest(path),receipt_sha256=digest(raw/'complete.json'),
                case=case,dt_ps=.001 if kind=='main' else .002,
                primary_window_ps=[800.,2400.] if kind=='main' else [640.,1600.],
                frames=320 if kind=='main' else 192))
    if len(records)!=4: raise ValueError('Two main states and both companion engines required')
    return records


def snapshots(record,main,native):
    from matterweave_gui.workspace import SavedConfigurations
    source=(main if record['archive']=='main' else native)/record['source']
    trajectory=SavedConfigurations(source); start,end=record['primary_window_ps']
    indices=[i for i,t in enumerate(trajectory.elapsed) if start<=t<end]
    times=[trajectory.elapsed[i] for i in indices]; steps=[trajectory.steps[i] for i in indices]
    if (len(indices)!=record['frames'] or times!=[start+5*i for i in range(len(indices))]
            or any(t!=s*record['dt_ps'] for t,s in zip(times,steps,strict=True))):
        raise ValueError('Complete registered primary configuration grid required')
    return trajectory,indices,times,steps


def frame_image(trajectory,index,record):
    from matterweave_gui.media import render_frame
    case=record['case']; engine='source' if record['name'].startswith('main-') else case['engine']
    title=f"Cu | Mishin | {engine} | target {case['target']:g} K | N864 | parent 0"
    return render_frame(trajectory[index],width=640,height=440,dt=record['dt_ps'],time_unit='ps',title=title)


def environment():
    import PIL
    import imageio_ffmpeg
    from matterweave_gui import media,trajectory,workspace
    original=read(ROOT/'benchmarks/results/copper-ensemble/media/manifest.json')
    old={Path(name).name:sha for name,sha in original['helpers_sha256'].items()}
    for module in (media,trajectory):
        if digest(module.__file__)!=old[Path(module.__file__).name]: raise ValueError('Historical coordinate renderer changed')
    return dict(program_sha256=digest(__file__),pillow=PIL.__version__,imageio_ffmpeg=imageio_ffmpeg.__version__,
        ffmpeg_sha256=digest(imageio_ffmpeg.get_ffmpeg_exe()),
        gui_helpers_sha256={Path(m.__file__).name:digest(m.__file__) for m in (media,trajectory,workspace)})


def verify(main,native,out):
    from PIL import Image
    import imageio_ffmpeg
    import numpy as np
    manifest=read(out/'manifest.json'); records=sources(main,native)
    if manifest['environment']!=environment() or manifest['sources']!=records:
        raise ValueError('Media inputs or environment changed')
    for name,sha in manifest['artifacts'].items():
        if digest(out/name)!=sha: raise ValueError('Media bytes changed: '+name)
    results=[]
    for record in records:
        trajectory,indices,times,steps=snapshots(record,main,native); name=record['name']
        saved=read(out/(name+'.json'))
        if (saved['steps']!=steps or saved['elapsed_ps']!=times or saved['interpolation']
                or saved['preview_frame_indices']!=list(range(81)) or saved['fps']!=20):
            raise ValueError('Saved physical-time or preview selection changed')
        reader=imageio_ffmpeg.read_frames(str(out/(name+'.mp4'))); meta=next(reader)
        if meta['size']!=(640,440) or abs(meta['fps']-20)>1e-9: raise ValueError('Video geometry or fps differs')
        count=0; maximum_mae=0.
        with Image.open(out/(name+'.gif')) as gif:
            if gif.n_frames!=81 or gif.size!=(640,440) or gif.info.get('loop')!=0:
                raise ValueError('Preview dimensions or frame count differs')
            for index,decoded in enumerate(reader):
                if index>=len(indices): raise ValueError('Extra decoded video frame')
                expected=frame_image(trajectory,indices[index],record)
                a=np.asarray(expected,dtype=np.int16); b=np.frombuffer(decoded,dtype=np.uint8).reshape(a.shape)
                maximum_mae=max(maximum_mae,float(np.mean(abs(a-b))))
                if index==0:
                    with Image.open(out/(name+'.png')) as poster:
                        if poster.convert('RGB').tobytes()!=expected.tobytes(): raise ValueError('Poster pixels differ')
                if index<81:
                    gif.seek(index); quantized=expected.quantize(colors=256,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE)
                    if gif.info.get('duration')!=50 or gif.convert('RGB').tobytes()!=quantized.convert('RGB').tobytes():
                        raise ValueError('Preview differs from the recorded-coordinate render')
                count+=1
        if count!=len(indices) or maximum_mae>8.: raise ValueError('Decoded video count or render error exceeds fixed bound')
        results.append(dict(name=name,video_frames=count,preview_frames=81,preview_pixels_exact=True,
            maximum_lossy_video_mean_absolute_RGB_error=maximum_mae,physical_time_ps=[times[0],times[-1]]))
    return dict(passed=True,movies=results,manifest_sha256=digest(out/'manifest.json'),
        scope='Actual registered primary-window coordinates. Videos retain every primary frame; '
        'GIF previews use the first 81 primary frames. No interpolation. Display radii are arbitrary. '
        'Individual crystal motion does not establish equilibration or ensemble uncertainty.')


def build(main,native,out):
    from PIL import Image
    import imageio_ffmpeg
    records=sources(main,native); env=environment(); out.mkdir(parents=True,exist_ok=False); outputs=[]
    for record in records:
        trajectory,indices,times,steps=snapshots(record,main,native); name=record['name']; frames=[]
        movie=out/(name+'.mp4'); writer=imageio_ffmpeg.write_frames(str(movie),(640,440),fps=20,
            codec='libx264',pix_fmt_out='yuv420p',ffmpeg_log_level='error',macro_block_size=8,
            output_params=['-threads','1','-crf','18'])
        writer.send(None)
        try:
            for j,index in enumerate(indices):
                frame=frame_image(trajectory,index,record); writer.send(frame.tobytes())
                if j==0: frame.save(out/(name+'.png'))
                if j<81: frames.append(frame.quantize(colors=256,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE))
        finally: writer.close()
        buffer=io.BytesIO(); frames[0].save(buffer,format='GIF',save_all=True,append_images=frames[1:],
            duration=50,loop=0,disposal=2,optimize=False)
        (out/(name+'.gif')).write_bytes(buffer.getvalue())
        write_json(out/(name+'.json'),dict(steps=steps,elapsed_ps=times,fps=20,interpolation=False,
            preview_frame_indices=list(range(81)),dt_ps=record['dt_ps'],time_unit='ps',
            recorded_frame_gap_ps=5.,coordinates_sha256=record['coordinates_sha256']))
        outputs.extend(out/(name+suffix) for suffix in ('.mp4','.png','.gif','.json'))
    write_json(out/'manifest.json',dict(sources=records,environment=env,artifacts={p.name:digest(p) for p in outputs}))
    result=verify(main,native,out); write_json(out/'verification.json',result); return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--main',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--verify',action='store_true'); args=parser.parse_args()
    result=(verify if args.verify else build)(args.main.resolve(),args.native.resolve(),args.out.resolve())
    print(json.dumps(result,indent=2))
