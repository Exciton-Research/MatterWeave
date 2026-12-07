// Recorded particle centers only. Display radii have no physical meaning.
export class ParticleScene {
    canvas;
    frame;
    yaw;
    pitch;
    zoom;
    gl;
    mode;
    ctx = null;
    selected = new Set();
    program = null;
    position = null;
    color = null;
    controller = new AbortController();
    observer;
    constructor(canvas, options = {}) {
        this.canvas = canvas;
        // Size the backing store before creating a graphics context. Resizing an
        // initialized surface repeatedly during hydration can lose its contents.
        const bounds = canvas.getBoundingClientRect();
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.max(1, Math.round(bounds.width * ratio));
        canvas.height = Math.max(1, Math.round(bounds.height * ratio));
        this.frame = null;
        this.yaw = 0.62;
        this.pitch = 0.38;
        this.zoom = 1;
        canvas.addEventListener("webglcontextlost", (event) => {
            event.preventDefault();
            options.onContextLost?.();
        }, { signal: this.controller.signal });
        this.gl = options.compatibility
            ? null
            : canvas.getContext("webgl", {
                antialias: true,
                alpha: true,
                preserveDrawingBuffer: true,
            });
        this.mode = this.gl ? "WebGL particle centers" : "Canvas particle centers";
        if (this.gl)
            this.setupGL();
        else
            this.ctx = canvas.getContext("2d");
        let drag = null;
        let down = null;
        canvas.addEventListener("pointerdown", (e) => {
            drag = [e.clientX, e.clientY];
            down = drag;
            canvas.setPointerCapture(e.pointerId);
        }, { signal: this.controller.signal });
        canvas.addEventListener("pointerup", (event) => {
            if (down &&
                Math.hypot(event.clientX - down[0], event.clientY - down[1]) < 4 &&
                options.onPick) {
                const row = this.pick(event.clientX, event.clientY);
                if (row != null)
                    options.onPick(row);
            }
            down = null;
            drag = null;
        }, { signal: this.controller.signal });
        canvas.addEventListener("pointercancel", () => {
            drag = null;
        }, { signal: this.controller.signal });
        canvas.addEventListener("pointermove", (e) => {
            if (!drag)
                return;
            this.yaw += (e.clientX - drag[0]) * 0.008;
            this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + (e.clientY - drag[1]) * 0.008));
            drag = [e.clientX, e.clientY];
            this.draw();
        }, { signal: this.controller.signal });
        canvas.addEventListener("wheel", (e) => {
            e.preventDefault();
            this.zoom = Math.max(0.25, Math.min(5, this.zoom * Math.exp(-e.deltaY * 0.001)));
            this.draw();
        }, { passive: false, signal: this.controller.signal });
        this.observer = new ResizeObserver(() => this.draw());
        this.observer.observe(canvas);
    }
    setupGL() {
        const gl = this.gl;
        const vertex = `attribute vec3 aPosition; attribute vec3 aColor; uniform vec2 uScale; uniform float uPointSize; varying vec3 vColor;
      void main(){gl_Position=vec4(aPosition.xy/uScale,aPosition.z/(uScale.y*5.0),1.0);gl_PointSize=uPointSize;vColor=aColor;}`;
        const fragment = `precision mediump float; varying vec3 vColor; uniform bool uParticles;
      void main(){if(!uParticles){gl_FragColor=vec4(vColor,1.0);return;}vec2 p=gl_PointCoord*2.0-1.0;float r=dot(p,p);if(r>1.0)discard;vec3 n=vec3(p.x,-p.y,sqrt(1.0-r));float light=.28+.72*max(dot(n,normalize(vec3(-.4,.6,1.0))),0.0);float shine=pow(max(dot(n,normalize(vec3(-.3,.5,1.0))),0.0),24.0)*.38;gl_FragColor=vec4(vColor*light+shine,1.0);}`;
        const compile = (type, code) => {
            const s = gl.createShader(type);
            gl.shaderSource(s, code);
            gl.compileShader(s);
            if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
                throw new Error(gl.getShaderInfoLog(s) || "Shader compilation failed");
            return s;
        };
        this.program = gl.createProgram();
        const vs = compile(gl.VERTEX_SHADER, vertex), fs = compile(gl.FRAGMENT_SHADER, fragment);
        gl.attachShader(this.program, vs);
        gl.attachShader(this.program, fs);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        gl.linkProgram(this.program);
        if (!gl.getProgramParameter(this.program, gl.LINK_STATUS))
            throw new Error(gl.getProgramInfoLog(this.program) || "Shader linking failed");
        this.position = gl.createBuffer();
        this.color = gl.createBuffer();
    }
    reset() {
        this.yaw = 0.62;
        this.pitch = 0.38;
        this.zoom = 1;
        this.draw();
    }
    setFrame(frame) {
        this.frame = frame;
        this.draw();
    }
    setSelection(rows) {
        this.selected = new Set(rows);
        this.draw();
    }
    pick(clientX, clientY) {
        if (!this.frame)
            return null;
        const rect = this.canvas.getBoundingClientRect();
        const { positions, extent } = this.geometry();
        const radius = Math.max(3, Math.min(17, 140 / Math.cbrt(positions.length))) * this.zoom +
            3;
        const hits = positions
            .map((p, i) => ({
            row: i,
            z: p[2],
            distance: Math.hypot(rect.left +
                rect.width / 2 +
                (p[0] * rect.height) / (extent * 2) -
                clientX, rect.top +
                rect.height / 2 -
                (p[1] * rect.height) / (extent * 2) -
                clientY),
        }))
            .filter((p) => p.distance <= radius)
            .sort((a, b) => a.z - b.z || a.distance - b.distance);
        return hits[0]?.row ?? null;
    }
    geometry() {
        const f = this.frame, bounds = f.corners?.length ? f.corners : f.positions;
        const low = [0, 1, 2].map((i) => Math.min(...bounds.map((p) => p[i]))), high = [0, 1, 2].map((i) => Math.max(...bounds.map((p) => p[i])));
        const center = low.map((v, i) => (v + high[i]) / 2), extent = (Math.max(...high.map((v, i) => v - low[i]), 0.1) * 0.82) / this.zoom;
        const rotate = (p) => {
            const [x, y, z] = p.map((v, i) => v - center[i]), rx = Math.cos(this.yaw) * x + Math.sin(this.yaw) * z, rz = -Math.sin(this.yaw) * x + Math.cos(this.yaw) * z;
            return [
                rx,
                Math.cos(this.pitch) * y - Math.sin(this.pitch) * rz,
                Math.sin(this.pitch) * y + Math.cos(this.pitch) * rz,
            ];
        };
        const palette = [
            [0.9, 0.64, 0.39],
            [0.4, 0.68, 0.98],
            [0.46, 0.82, 0.68],
            [0.76, 0.58, 0.95],
            [0.95, 0.53, 0.6],
        ];
        const types = [...new Set(f.labels)], colors = f.labels.map((label, index) => this.selected.has(index)
            ? [1, 1, 0.5]
            : palette[types.indexOf(label) % palette.length]);
        const positions = f.positions.map(rotate), edges = [];
        for (let i = 0; i < (f.corners?.length || 0); i++)
            for (let j = i + 1; j < f.corners.length; j++)
                if (i ^ j && !((i ^ j) & ((i ^ j) - 1)))
                    edges.push(rotate(f.corners[i]), rotate(f.corners[j]));
        return { positions, colors, edges, extent };
    }
    draw() {
        const rect = this.canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
        if (!rect.width || !rect.height)
            return;
        const width = Math.round(rect.width * dpr), height = Math.round(rect.height * dpr);
        if (this.canvas.width !== width || this.canvas.height !== height) {
            this.canvas.width = width;
            this.canvas.height = height;
        }
        if (!this.frame) {
            if (this.gl) {
                this.gl.clearColor(0, 0, 0, 0);
                this.gl.clear(this.gl.COLOR_BUFFER_BIT | this.gl.DEPTH_BUFFER_BIT);
            }
            else
                this.ctx?.clearRect(0, 0, width, height);
            return;
        }
        const { positions, colors, edges, extent } = this.geometry(), aspect = width / height;
        const radius = Math.max(3, Math.min(17, 140 / Math.cbrt(positions.length))) *
            dpr *
            this.zoom;
        if (this.gl) {
            const gl = this.gl;
            gl.viewport(0, 0, width, height);
            gl.clearColor(0, 0, 0, 0);
            gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
            gl.enable(gl.DEPTH_TEST);
            gl.useProgram(this.program);
            gl.uniform2f(gl.getUniformLocation(this.program, "uScale"), extent * aspect, extent);
            const upload = (buffer, name, values) => {
                gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
                gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(values.flat()), gl.DYNAMIC_DRAW);
                const a = gl.getAttribLocation(this.program, name);
                gl.enableVertexAttribArray(a);
                gl.vertexAttribPointer(a, 3, gl.FLOAT, false, 0, 0);
            };
            if (edges.length) {
                upload(this.position, "aPosition", edges);
                upload(this.color, "aColor", edges.map(() => [0.28, 0.4, 0.57]));
                gl.uniform1i(gl.getUniformLocation(this.program, "uParticles"), 0);
                gl.drawArrays(gl.LINES, 0, edges.length);
            }
            upload(this.position, "aPosition", positions);
            upload(this.color, "aColor", colors);
            gl.uniform1f(gl.getUniformLocation(this.program, "uPointSize"), radius * 2);
            gl.uniform1i(gl.getUniformLocation(this.program, "uParticles"), 1);
            gl.drawArrays(gl.POINTS, 0, positions.length);
        }
        else {
            const ctx = this.ctx;
            ctx.clearRect(0, 0, width, height);
            const project = (p) => [
                width / 2 + (p[0] * height) / (extent * 2),
                height / 2 - (p[1] * height) / (extent * 2),
            ];
            ctx.strokeStyle = "#455d7d";
            ctx.lineWidth = dpr;
            for (let i = 0; i < edges.length; i += 2) {
                ctx.beginPath();
                ctx.moveTo(...project(edges[i]));
                ctx.lineTo(...project(edges[i + 1]));
                ctx.stroke();
            }
            positions
                .map((p, i) => ({ p, i }))
                .sort((a, b) => b.p[2] - a.p[2])
                .forEach(({ p, i }) => {
                const [x, y] = project(p), c = colors[i].map((v) => Math.round(v * 255));
                const g = ctx.createRadialGradient(x - radius * 0.3, y - radius * 0.3, 0, x, y, radius);
                g.addColorStop(0, `rgb(${c.map((v) => Math.min(v + 45, 255))})`);
                g.addColorStop(0.55, `rgb(${c})`);
                g.addColorStop(1, `rgb(${c.map((v) => Math.round(v * 0.35))})`);
                ctx.fillStyle = g;
                ctx.beginPath();
                ctx.arc(x, y, radius, 0, Math.PI * 2);
                ctx.fill();
            });
        }
    }
    dispose() {
        this.controller.abort();
        this.observer.disconnect();
        if (this.gl) {
            this.gl.deleteBuffer(this.position);
            this.gl.deleteBuffer(this.color);
            this.gl.deleteProgram(this.program);
        }
    }
}
