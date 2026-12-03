"""Explicit native reset-coordinate endpoints; ordinary seed resets unchanged."""
from contextlib import ExitStack
import math

SCENES=('stack','pickplacecan','two-arm-handover','nut-assembly','wipe')
SCHEMA='native-reset-coordinate-boundary/1'
TASK_OBJECTS={'stack':'cubea','pickplacecan':'can','two-arm-handover':'hammer','nut-assembly':'squarenut'}


def domain(scene):
    if scene not in SCENES:raise ValueError('unsupported native reset domain')
    return dict(schema=SCHEMA,coordinates={'x':[0.,1.],'y':[0.,1.]},
        scope=('Native Wipe path starting coordinate endpoints, retaining the original path generator.' if scene=='wipe' else
               'Native task-object placement coordinate endpoints, retaining other objects, original radius margins and validity rejection.'),
        iid_scope='Uniform original reset seeds unchanged; these coordinates are directed only, not an object-space IID claim.')


class NativeResetBoundary:
    def __init__(self,scene,directive=None):
        self.scene=scene;self.directive=directive;self.calls=[];self.placements=[];self.geometry_checks=[];self.stack=ExitStack();self.current_object=None
        if directive is not None:
            if (set(directive)!={'schema','axis','fraction'} or scene not in SCENES or directive.get('schema')!=SCHEMA or directive.get('axis') not in ('x','y')
                    or directive.get('fraction') not in (0.,1.) or type(directive.get('fraction')) is bool):
                raise ValueError('invalid directed native reset coordinate')

    def _record(self,name,low,high,original):
        if not all(math.isfinite(float(x)) for x in (low,high,original)) or high<low:
            raise ValueError('invalid original native coordinate interval')
        if high==low:return original
        value=low+self.directive['fraction']*(high-low)
        self.calls.append(dict(sampler=name,axis=self.directive['axis'],lower=float(low),upper=float(high),
                               original_draw=float(original),applied=float(value),fraction=self.directive['fraction']))
        return value

    def _install(self,sampler_class,arena_class):
        if self.directive is None:return
        axis=self.directive['axis']
        if self.scene=='wipe':
            original=arena_class.sample_start_pos
            def start(arena):
                # Consume exactly the native direction/x/y draws. Only the
                # selected starting coordinate changes; path rejection remains
                # the unmodified native generator, including at table edges.
                result=original(arena).copy();index=('x','y').index(axis)
                extent=arena.table_half_size[index]*arena.coverage_factor-arena.line_width/2
                result[index]=self._record('WipeArena.sample_start_pos',-extent,extent,result[index])
                self.placements.append(dict(sampler='WipeArena.sample_start_pos',position=result.tolist()))
                return result
            arena_class.sample_start_pos=start;self.stack.callback(setattr,arena_class,'sample_start_pos',original)
        else:
            name='_sample_'+axis;original=getattr(sampler_class,name)
            def coordinate(sampler,object_horizontal_radius):
                result=original(sampler,object_horizontal_radius)
                obj=self.current_object
                if obj is None or obj.name.casefold()!=TASK_OBJECTS[self.scene]:return result
                if abs(float(obj.horizontal_radius)-object_horizontal_radius)>1e-12:raise ValueError('native sampling object identity mismatch')
                low,high=getattr(sampler,axis+'_range')
                if sampler.ensure_object_boundary_in_range:
                    low+=object_horizontal_radius;high-=object_horizontal_radius
                return self._record(sampler.name,low,high,result)
            setattr(sampler_class,name,coordinate);self.stack.callback(setattr,sampler_class,name,original)
            native_sample=sampler_class.sample
            def sample(sampler,fixtures=None,reference=None,on_top=True):
                objects=sampler.mujoco_objects;context=self
                class TrackedObjects(list):
                    def __iter__(items):
                        for obj in super().__iter__():
                            context.current_object=obj
                            yield obj
                # Track the existing native loop without changing object order,
                # instances or validity checks. Only the named task object is
                # constrained; unused objects are not forced onto the same edge.
                sampler.mujoco_objects=TrackedObjects(objects)
                try:result=native_sample(sampler,fixtures=fixtures,reference=reference,on_top=on_top)
                finally:sampler.mujoco_objects=objects;self.current_object=None
                base=(sampler.reference_pos if reference is None else result[reference][0] if isinstance(reference,str) else reference)
                index=('x','y').index(axis)
                for obj in sampler.mujoco_objects:
                    if obj.name.casefold()!=TASK_OBJECTS[self.scene]:continue
                    pos,quat,_=result[obj.name];low,high=getattr(sampler,axis+'_range')
                    if sampler.ensure_object_boundary_in_range:low+=obj.horizontal_radius;high-=obj.horizontal_radius
                    if high<=low:continue
                    expected=float(base[index]+low+self.directive['fraction']*(high-low))
                    if abs(float(pos[index])-expected)>1e-12:raise ValueError('native returned placement did not realize the directed coordinate')
                    self.placements.append(dict(sampler=sampler.name,object=obj.name,body=obj.root_body,
                        position=list(map(float,pos)),quaternion=list(map(float,quat)),expected_world_coordinate=expected))
                return result
            sampler_class.sample=sample;self.stack.callback(setattr,sampler_class,'sample',native_sample)

    def __enter__(self):
        if self.directive is not None:
            from robosuite.utils.placement_samplers import UniformRandomSampler
            from robosuite.models.arenas.wipe_arena import WipeArena
            self._install(UniformRandomSampler,WipeArena)
        return self

    def clear(self):self.calls=[];self.placements=[];self.geometry_checks=[]

    def verify_geometry(self,env,model,data):
        if self.directive is None:return
        axis=('x','y').index(self.directive['axis']);checks=[]
        if self.scene=='wipe':
            arena=env.model.mujoco_arena;clusters=2 if arena.two_clusters else 1
            indices=[0,len(arena.markers)//2] if clusters==2 else [0]
            if len(self.placements)<clusters:raise ValueError('native Wipe reset path starts missing')
            for index,item in zip(indices,self.placements[-clusters:]):
                body=model.body(arena.markers[index].root_body).id;actual=float(model.body_pos[body,axis]);expected=item['position'][axis]
                checks.append(dict(body=arena.markers[index].root_body,frame='native table-local marker body_pos',actual=actual,expected=expected))
        else:
            ignored=set()
            if getattr(env,'single_object_mode',0) in (1,2):
                if not getattr(env,'obj_to_use',None):raise ValueError('native active object identity unresolved')
                ignored={o.name for o in getattr(env,'objects',getattr(env,'nuts',[])) if o.name!=env.obj_to_use}
            latest={p['body']:p for p in self.placements}
            for name,item in latest.items():
                if item['object'] in ignored:
                    checks.append(dict(body=name,status='NATIVE_UNUSED_OBJECT_REMOVED'));continue
                body=model.body(name).id
                checks.append(dict(body=name,frame='world body origin',actual=float(data.xpos[body,axis]),expected=item['expected_world_coordinate']))
        active=[c for c in checks if 'actual' in c]
        if not active:raise ValueError('native boundary has no active geometry readback')
        for check in active:
            check['absolute_error']=abs(check['actual']-check['expected'])
            check['status']='PASS' if math.isfinite(check['absolute_error']) and check['absolute_error']<=1e-10 else 'FAIL'
        self.geometry_checks=checks
        if any(c['status']=='FAIL' for c in checks):raise ValueError('actual reset geometry missed the native coordinate endpoint')

    def receipt(self):
        if self.directive is None:return None
        if not self.calls or not self.placements or not self.geometry_checks:raise ValueError('directed native reset coordinate lacks actual sampling/placement/geometry proof')
        return dict(schema=SCHEMA,scene=self.scene,directive=self.directive,calls=self.calls,placements=self.placements,geometry_checks=self.geometry_checks,
            scope='Actual reset sampler coordinate calls, not task/safety labels. Original native ranges/radius margins/rejection and nonselected random draws retained. No seed screening or rollout-state intervention.')

    def __exit__(self,*exc):return self.stack.__exit__(*exc)
